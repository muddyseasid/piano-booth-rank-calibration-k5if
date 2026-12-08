"""Offline replay harness that shares the exact online scoring code path.

The key consistency invariant: offline evaluation calls
``BoothOrchestrator.run_rank_pipeline`` — the same function the HTTP handler
``POST /api/piano/rank`` invokes — and the HTTP cross-check replays the same
requests over a live ``ThreadingHTTPServer`` bound to the same orchestrator.
No scoring logic is re-implemented in the calibration workflow.
"""

from __future__ import annotations

import contextlib
import json
import math
import threading
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from piano_booth_rank.acoustics_ranker.contracts import AcousticsRankResult
from piano_booth_rank.booth_orchestrator import BoothOrchestrator
from piano_booth_rank.server import create_http_server

from .contracts import AnnotatedCase, CaseVersionRow


def extract_fit_samples(
    orch: BoothOrchestrator,
    cases: Sequence[AnnotatedCase],
    booths_raw: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[list[float], int]]]:
    """Extract ``(raw_logits_in_pool_order, label_index)`` for fit cases.

    Logits come from the public ``score_booths`` entry with a neutral T=1;
    temperature does not affect raw logits. The pool order is the dataset's
    embedded booth order, so the target index is stable across runs.
    """
    parser = orch.ctx_parser
    booths = parser.parse_booths(booths_raw)
    booth_ids = [b.booth_id for b in booths]
    norm_report = orch.welford_norm.fit_transform(booths)

    samples_by_period: dict[str, list[tuple[list[float], int]]] = {}
    for case in cases:
        if case.split != "fit" or not case.legitimate or not case.label_booth_id:
            continue
        context = parser.parse_context(dict(case.request))
        rank_result = orch.acoustics_ranker.score_booths(
            context, booths, norm_report, temperature_override=1.0
        )
        if rank_result.ood_rejected:
            raise RuntimeError(
                f"Fit case {case.request_id} was rejected by the scoring gate; "
                "annotated fit requests must be in-domain and admissible"
            )
        logit_by_id = {item.booth_id: float(item.raw_logit) for item in rank_result.ranked_booths}
        logits = [logit_by_id[bid] for bid in booth_ids]
        if case.label_booth_id not in booth_ids:
            raise RuntimeError(f"Label {case.label_booth_id} not in booth pool for {case.request_id}")
        target_idx = booth_ids.index(case.label_booth_id)
        samples_by_period.setdefault(case.period, []).append((logits, target_idx))
    return samples_by_period


def _nll(probability: float | None) -> float | None:
    if probability is None:
        return None
    return -math.log(max(1e-12, float(probability)))


def _row_from_pipeline_dict(case: AnnotatedCase, version: str, result: Mapping[str, Any]) -> CaseVersionRow:
    rejected = bool(result.get("ood_rejected"))
    ranked = result.get("ranked_booths", []) or []
    label_id = case.label_booth_id

    label_rank = None
    label_prob = None
    top1_id = None
    top1_prob = None
    top1_hit = False
    label_in_top3 = False
    if not rejected and ranked:
        top1_id = ranked[0].get("booth_id")
        top1_prob = float(ranked[0].get("calibrated_prob"))
        for item in ranked:
            if item.get("booth_id") == label_id:
                label_rank = int(item.get("rank", 0)) or None
                label_prob = float(item.get("calibrated_prob"))
                break
        top1_hit = label_id is not None and top1_id == label_id
        label_in_top3 = label_rank is not None and label_rank <= 3

    final_ids = [item.get("booth_id") for item in result.get("final_booths", []) or []]
    label_in_final = (label_id in final_ids) if (label_id and final_ids) else None

    return CaseVersionRow(
        request_id=case.request_id,
        period=case.period,
        split=case.split,
        legitimate=case.legitimate,
        label_booth_id=label_id,
        version=version,
        policy_version=result.get("policy_version"),
        config_hash=result.get("config_hash"),
        temperature_used=result.get("temperature"),
        ood_rejected=rejected,
        rejection_reason=result.get("rejection_reason"),
        free_energy=result.get("free_energy"),
        ranked_booth_ids=[item.get("booth_id") for item in ranked],
        top1_booth_id=top1_id,
        top1_probability=top1_prob,
        label_rank=label_rank,
        label_probability=label_prob,
        label_nll=_nll(label_prob),
        top1_hit=top1_hit,
        label_in_top3=label_in_top3,
        label_in_final=label_in_final,
        final_booth_ids=final_ids,
    )


def replay_pipeline(
    orch: BoothOrchestrator,
    cases: Sequence[AnnotatedCase],
    booths_raw: Sequence[Mapping[str, Any]],
    *,
    version: str,
) -> tuple[list[CaseVersionRow], dict[str, dict[str, Any]]]:
    """Replay cases through the full orchestrator pipeline (online-equivalent)."""
    rows: list[CaseVersionRow] = []
    raw_results: dict[str, dict[str, Any]] = {}
    for case in cases:
        result = orch.run_rank_pipeline(
            dict(case.request),
            booths_raw=booths_raw,
            record_ledger=False,
        )
        raw_results[case.request_id] = result
        rows.append(_row_from_pipeline_dict(case, version, result))
    return rows, raw_results


def replay_with_temperature_map(
    orch: BoothOrchestrator,
    cases: Sequence[AnnotatedCase],
    booths_raw: Sequence[Mapping[str, Any]],
    temperature_by_period: Mapping[str, float],
    *,
    version: str = "candidate_preview",
    free_energy_threshold: float | None = None,
    fallback_temperature: float | None = None,
) -> list[CaseVersionRow]:
    """Rank-stage preview of a candidate era-temperature map before publishing.

    Uses the exact same parser/Welford/``score_booths`` call as
    ``run_rank_pipeline``; the temperature is resolved from the *parsed*
    context period exactly as the published ranker would
    (``temperature_by_period[period]`` else the policy scalar fallback), and
    only the free-energy threshold may be overridden. The post-publish official
    replay must match these rows when the candidate policy carries the same T
    map and threshold.
    """
    parser = orch.ctx_parser
    booths = parser.parse_booths(booths_raw)
    norm_report = orch.welford_norm.fit_transform(booths)
    rows: list[CaseVersionRow] = []
    active = orch.vault.get_active_policy()
    global_fallback = (
        float(fallback_temperature)
        if fallback_temperature is not None
        else float(active.payload["temperature"])
    )
    for case in cases:
        context = parser.parse_context(dict(case.request))
        temp = float(temperature_by_period.get(context.repertoire_period, global_fallback))
        rank_result: AcousticsRankResult = orch.acoustics_ranker.score_booths(
            context,
            booths,
            norm_report,
            temperature_override=temp,
            free_energy_threshold_override=free_energy_threshold,
        )
        rows.append(_row_from_rank_result(case, version, active.version, active.config_hash, rank_result))
    return rows


def _row_from_rank_result(
    case: AnnotatedCase,
    version: str,
    policy_version: int,
    config_hash: str,
    result: AcousticsRankResult,
) -> CaseVersionRow:
    rejected = result.ood_rejected
    ranked = result.ranked_booths
    label_id = case.label_booth_id
    label_rank: int | None = None
    label_prob: float | None = None
    top1_id = ranked[0].booth_id if ranked else None
    top1_prob = float(ranked[0].calibrated_prob) if ranked else None
    for item in ranked:
        if item.booth_id == label_id:
            label_rank = item.rank
            label_prob = float(item.calibrated_prob)
            break
    return CaseVersionRow(
        request_id=case.request_id,
        period=case.period,
        split=case.split,
        legitimate=case.legitimate,
        label_booth_id=label_id,
        version=version,
        policy_version=policy_version,
        config_hash=config_hash,
        temperature_used=result.temperature,
        ood_rejected=rejected,
        rejection_reason=result.rejection_reason,
        free_energy=result.free_energy if math.isfinite(result.free_energy) else None,
        ranked_booth_ids=[item.booth_id for item in ranked],
        top1_booth_id=top1_id,
        top1_probability=top1_prob,
        label_rank=label_rank,
        label_probability=label_prob,
        label_nll=_nll(label_prob),
        top1_hit=label_id is not None and top1_id == label_id,
        label_in_top3=label_rank is not None and label_rank <= 3,
        label_in_final=None,
        final_booth_ids=[],
    )


@contextlib.contextmanager
def live_http_server(orch: BoothOrchestrator, host: str = "127.0.0.1", port: int = 0) -> Iterator[int]:
    """Start the real stdlib HTTP rank service bound to ``orch`` in a thread."""
    server = create_http_server(host=host, port=port, orchestrator=orch)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, name="calib-http-check", daemon=True)
    thread.start()
    try:
        yield actual_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def http_post_rank(port: int, case: AnnotatedCase, booths_raw: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """POST one annotated request to the live ``/api/piano/rank`` endpoint."""
    body = json.dumps(
        {"request": dict(case.request), "booths": list(booths_raw), "record_ledger": False},
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/piano/rank",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 (local loopback)
        return json.loads(response.read().decode("utf-8"))


def http_replay_all(
    port: int, cases: Sequence[AnnotatedCase], booths_raw: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for case in cases:
        results[case.request_id] = http_post_rank(port, case, booths_raw)
    return results


def compare_http_vs_pipeline(
    http_results: Mapping[str, Mapping[str, Any]],
    pipeline_results: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare wire-level HTTP responses against in-process pipeline replays."""
    per_case: dict[str, dict[str, Any]] = {}
    max_prob_diff = 0.0
    max_logit_diff = 0.0
    mismatches: list[str] = []
    for request_id, http_res in http_results.items():
        pipe_res = pipeline_results.get(request_id)
        if pipe_res is None:
            mismatches.append(f"{request_id}: missing offline result")
            continue
        prob_diff = 0.0
        logit_diff = 0.0
        http_ranked = {item["booth_id"]: item for item in http_res.get("ranked_booths", [])}
        pipe_ranked = {item["booth_id"]: item for item in pipe_res.get("ranked_booths", [])}
        if set(http_ranked) != set(pipe_ranked):
            mismatches.append(f"{request_id}: booth set differs")
        for booth_id, http_item in http_ranked.items():
            pipe_item = pipe_ranked.get(booth_id)
            if pipe_item is None:
                continue
            prob_diff = max(
                prob_diff,
                abs(float(http_item["calibrated_prob"]) - float(pipe_item["calibrated_prob"])),
            )
            logit_diff = max(
                logit_diff,
                abs(float(http_item["raw_logit"]) - float(pipe_item["raw_logit"])),
            )
        reject_match = bool(http_res.get("ood_rejected")) == bool(pipe_res.get("ood_rejected"))
        reason_match = http_res.get("rejection_reason") == pipe_res.get("rejection_reason")
        temp_match = http_res.get("temperature") == pipe_res.get("temperature")
        row_ok = prob_diff < 1e-9 and logit_diff < 1e-8 and reject_match and reason_match and temp_match
        max_prob_diff = max(max_prob_diff, prob_diff)
        max_logit_diff = max(max_logit_diff, logit_diff)
        per_case[request_id] = {
            "prob_max_abs_diff": round(prob_diff, 12),
            "logit_max_abs_diff": round(logit_diff, 10),
            "rejection_match": reject_match,
            "reason_match": reason_match,
            "temperature_match": temp_match,
            "match": row_ok,
        }
        if not row_ok:
            mismatches.append(request_id)
    return {
        "checked_requests": len(http_results),
        "all_match": not mismatches,
        "max_prob_abs_diff": max_prob_diff,
        "max_logit_abs_diff": max_logit_diff,
        "mismatched_request_ids": mismatches[:20],
        "per_case": per_case,
    }


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return target
