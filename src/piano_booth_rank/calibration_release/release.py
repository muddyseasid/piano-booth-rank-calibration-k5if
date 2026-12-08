"""End-to-end version-switch calibration release workflow.

Stages (all leakage-safe):

1. Load annotated corpus and audit fit/accept request-id disjointness.
2. Extract raw logits for fit requests through the production ranker.
3. Fit per-era T + bootstrap stability; select era sharing via fit-only CV.
4. Replay the accept set on the OLD active policy (v1, global T=1.15) through
   the full pipeline; cross-check a live HTTP replay.
5. Build the candidate policy with the era-grouped temperature map and preview
   it on accept (same scoring code, candidate T/threshold overrides).
6. Apply the FRR gate. On failure: write the sheet, publish nothing, old stays.
7. Stale-lock drill (wrong expected_version must fail and leave v1 active).
8. Publish the candidate via the vault (optimistic lock + cache broadcast),
   replay the NEW version through the pipeline and live HTTP, verify equivalence.
9. On any post-publish switch integrity failure, roll back to the old version.
10. Write ``version_switch_eval.json`` and ``换版评估单.md`` plus the policy JSON.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from piano_booth_rank.booth_orchestrator import BoothOrchestrator, default_project_root
from piano_booth_rank.conservatory_vault import StalePolicyVersionError

from .contracts import ACCEPT_SPLIT, FIT_SPLIT
from .dataset import audit_split_disjointness, load_dataset, parse_cases
from .evaluation import aggregate_nll_ci, compute_metrics, evaluate_release_gate
from .fitting import (
    fit_temperature,
    paired_bootstrap_delta,
    select_grouping,
    scheme_temperature_map,
)
from .replay import (
    compare_http_vs_pipeline,
    extract_fit_samples,
    http_replay_all,
    live_http_server,
    replay_pipeline,
    replay_with_temperature_map,
    write_json_atomic,
)
from .report import render_markdown

PUBLISH_AUTHOR = "calibration_release_bot"


@dataclass
class ReleaseOutcome:
    decision: str
    report: dict[str, Any]
    json_path: Path
    markdown_path: Path
    policy_path: Path | None = None
    db_path: Path | None = None
    error: str | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _reset_sqlite_files(db_path: Path) -> None:
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        sidecar = Path(str(db_path) + suffix)
        if sidecar.exists():
            sidecar.unlink()


def run_release(
    *,
    dataset_path: str | Path,
    out_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    reset_db: bool = True,
    publish: bool = True,
    http_check: bool = True,
    n_boot: int = 120,
    cv_folds: int = 3,
    cv_repeats: int = 4,
    seed: int = 20261208,
    author: str = PUBLISH_AUTHOR,
    candidate_mutator: Callable[[dict[str, Any]], Mapping[str, Any] | None] | None = None,
) -> ReleaseOutcome:
    """Run the full calibration + version-switch evaluation and write the sheet."""
    root = default_project_root()
    dataset_path = Path(dataset_path)
    out_dir = Path(out_dir) if out_dir else root / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "version_switch_eval.json"
    markdown_path = out_dir / "换版评估单.md"
    policy_path = out_dir / "calibrated_policy_v2.json"

    db_path = Path(db_path) if db_path else root / "data" / "calibration_release.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if reset_db:
        _reset_sqlite_files(db_path)

    # ---- 1. Corpus load + leakage audit -------------------------------------
    doc = load_dataset(dataset_path)
    cases = parse_cases(doc)
    audit = audit_split_disjointness(cases)
    booths_raw = list(doc.get("booths", []))
    if not booths_raw:
        raise ValueError("Dataset document is missing the shared 'booths' pool")
    fit_cases = [c for c in cases if c.split == FIT_SPLIT]
    accept_cases = [c for c in cases if c.split == ACCEPT_SPLIT]

    orch = BoothOrchestrator(
        db_path=db_path,
        ledger_export_path=out_dir / "ledger_export_release.json",
    )
    old_snapshot = orch.vault.get_active_policy()
    old_version = int(old_snapshot.version)
    old_payload = dict(old_snapshot.payload)
    old_temperature = float(old_payload["temperature"])
    old_threshold = float(old_payload["ood_free_energy_threshold"])

    report: dict[str, Any] = {
        "report_title": "琴房精排温度校准 · 换版评估单",
        "generated_at": _utc_now(),
        "entry": {
            "command": "PYTHONPATH=src python3 -m piano_booth_rank.cli calibrate-release",
            "dataset_path": str(dataset_path),
            "dataset_id": doc.get("dataset_id"),
            "seed": doc.get("seed", seed),
            "out_dir": str(out_dir),
        },
        "split_audit": audit,
        "old_version": {
            "version": old_version,
            "policy_name": old_payload.get("policy_name"),
            "config_hash": old_snapshot.config_hash,
            "temperature": old_temperature,
            "temperature_by_period": dict(old_payload.get("temperature_by_period", {})),
            "ood_free_energy_threshold": old_threshold,
        },
        "decision": "PENDING",
        "rules": [
            "fit/accept request ids disjoint; grouping/fitting uses fit only",
            "offline replay and online rank share BoothOrchestrator.run_rank_pipeline",
            "release blocked when legitimate-request FRR increases",
            "publish via optimistic-lock vault; failure keeps/rolls back old version",
        ],
    }

    switch_info: dict[str, Any] = {"stale_drill": None, "publish": None, "rollback": None}
    http_info: dict[str, Any] = {"old": None, "new": None}
    decision = "REJECTED_FRR"

    with contextlib.ExitStack() as stack:
        port = None
        if http_check:
            port = stack.enter_context(live_http_server(orch))

        # ---- 2. Old-version acceptance replay (+ live HTTP cross-check) --------
        old_rows, old_raw = replay_pipeline(
            orch, accept_cases, booths_raw, version=f"old_v{old_version}"
        )
        old_metrics = compute_metrics(old_rows, version=f"old_v{old_version}")
        if port is not None:
            old_http_raw = http_replay_all(port, accept_cases, booths_raw)
            http_info["old"] = compare_http_vs_pipeline(old_http_raw, old_raw)

        # ---- 3. Fit samples + per-era diagnostics + grouping ------------------
        fit_samples = extract_fit_samples(orch, fit_cases, booths_raw)
        global_rows = [s[0] for era in fit_samples.values() for s in era]
        global_targets = [s[1] for era in fit_samples.values() for s in era]
        global_t, global_nll = fit_temperature(global_rows, global_targets)

        grouping = select_grouping(
            fit_samples,
            n_boot=n_boot,
            cv_folds=cv_folds,
            cv_repeats=cv_repeats,
            seed=seed,
        )
        t_map = dict(grouping.temperature_by_period)

        # ---- 4. Candidate policy ---------------------------------------------
        candidate: dict[str, Any] = dict(old_payload)
        candidate.pop("policy_version", None)
        candidate["policy_name"] = f"{str(old_payload.get('policy_name', 'conservatory'))}-era-shared-temp-v2"
        candidate["temperature"] = global_t
        candidate["temperature_by_period"] = t_map
        candidate_threshold = old_threshold
        if candidate_mutator is not None:
            mutated = candidate_mutator(dict(candidate))
            if mutated is not None:
                candidate = dict(mutated)
        candidate_threshold = float(candidate.get("ood_free_energy_threshold", old_threshold))

        write_json_atomic(policy_path, candidate)
        report["new_candidate"] = {
            "policy_name": candidate["policy_name"],
            "temperature": candidate["temperature"],
            "temperature_by_period": dict(candidate.get("temperature_by_period", {})),
            "ood_free_energy_threshold": candidate_threshold,
            "policy_path": str(policy_path),
        }
        report["grouping"] = grouping.to_dict()

        # ---- 5. Scheme contrast on accept (calibration evidence) --------------
        era_t_mle = {p: d.t_mle for p, d in grouping.era_diagnostics.items()}
        contrast_specs = [
            ("global_refit", "全局单一温度（拟合集 NLL 拟合）",
             scheme_temperature_map("global", era_t_mle, global_t, t_map)),
            ("per_era", "五时期各自独立温度",
             scheme_temperature_map("per_era", era_t_mle, global_t, t_map)),
            ("grouped_selected", "CV 选中的共用温度分组",
             scheme_temperature_map("grouped", era_t_mle, global_t, t_map)),
        ]
        scheme_contrast = []
        for scheme_key, label, scheme_map in contrast_specs:
            contrast_rows = replay_with_temperature_map(
                orch, accept_cases, booths_raw, scheme_map,
                version=f"contrast_{scheme_key}",
                free_energy_threshold=old_threshold,
            )
            m = compute_metrics(contrast_rows, version=scheme_key)
            scheme_contrast.append({
                "scheme": scheme_key,
                "label": label,
                "temperature_spec": _spec_string(scheme_map),
                **m.to_dict(),
            })
        report["scheme_contrast"] = scheme_contrast

        # ---- 6. Candidate preview + FRR gate ----------------------------------
        gate_preview_rows = replay_with_temperature_map(
            orch, accept_cases, booths_raw,
            candidate.get("temperature_by_period", t_map),
            version="candidate_preview",
            free_energy_threshold=candidate_threshold,
            fallback_temperature=float(candidate["temperature"]),
        )
        new_preview_metrics = compute_metrics(gate_preview_rows, version="candidate_preview")
        gate = evaluate_release_gate(old_metrics, new_preview_metrics)
        report["gate"] = gate.to_dict()

        new_rows: list = gate_preview_rows
        new_metrics = new_preview_metrics

        if not gate.passed:
            decision = "REJECTED_FRR"
            report["metrics"] = {"old": old_metrics.to_dict(), "new": new_metrics.to_dict()}
            report["paired_nll"] = aggregate_nll_ci(old_rows, new_rows)
            report["nll_bootstrap_ci"] = paired_bootstrap_delta(
                [r.label_nll for r in old_rows if r.label_nll is not None],
                [r.label_nll for r in new_rows if r.label_nll is not None],
            ) if _paired_length_ok(old_rows, new_rows) else {}
            report["switch"] = switch_info
            report["http_consistency"] = http_info
            report["rows_old"] = [r.to_dict() for r in old_rows]
            report["rows_new"] = [r.to_dict() for r in new_rows]
            report["decision"] = decision
            report["markdown_path"] = str(markdown_path)
            report["json_path"] = str(json_path)
            _write_report_files(report, json_path, markdown_path)
            return ReleaseOutcome(
                decision=decision, report=report, json_path=json_path,
                markdown_path=markdown_path, policy_path=policy_path, db_path=db_path,
            )

        if not publish:
            decision = "DRY_RUN_PASSED"
            report["metrics"] = {"old": old_metrics.to_dict(), "new": new_metrics.to_dict()}
            report["paired_nll"] = aggregate_nll_ci(old_rows, new_rows)
            report["nll_bootstrap_ci"] = paired_bootstrap_delta(
                [r.label_nll for r in old_rows if r.label_nll is not None],
                [r.label_nll for r in new_rows if r.label_nll is not None],
            ) if _paired_length_ok(old_rows, new_rows) else {}
            report["switch"] = switch_info
            report["http_consistency"] = http_info
            report["rows_old"] = [r.to_dict() for r in old_rows]
            report["rows_new"] = [r.to_dict() for r in new_rows]
            report["decision"] = decision
            report["markdown_path"] = str(markdown_path)
            report["json_path"] = str(json_path)
            _write_report_files(report, json_path, markdown_path)
            return ReleaseOutcome(
                decision=decision, report=report, json_path=json_path,
                markdown_path=markdown_path, policy_path=policy_path, db_path=db_path,
            )

        # ---- 7. Stale-lock switch-failure drill (old version must survive) ----
        versions_before = [v.version for v in orch.vault.list_versions()]
        try:
            orch.publish_policy(
                candidate, expected_version=old_version + 99, author="release_stale_drill"
            )
            drill = {
                "attempted_expected": old_version + 99,
                "active_before": old_version,
                "outcome": "UNEXPECTED_SUCCESS",
                "active_after": orch.vault.get_active_policy().version,
            }
        except StalePolicyVersionError as exc:
            drill = {
                "attempted_expected": old_version + 99,
                "active_before": old_version,
                "error_code": exc.code,
                "error": str(exc),
                "active_after": orch.vault.get_active_policy().version,
                "versions_before": versions_before,
                "versions_after": [v.version for v in orch.vault.list_versions()],
                "old_temperature_still_served": float(
                    orch.vault.get_active_policy().payload["temperature"]
                ) == old_temperature,
            }
        switch_info["stale_drill"] = drill

        # ---- 8. Real publish with optimistic lock -----------------------------
        new_version = old_version + 1
        try:
            pub = orch.publish_policy(
                candidate, expected_version=old_version, author=author
            )
            pub["author"] = author
            switch_info["publish"] = pub
            active_after = orch.vault.get_active_policy()
            if int(active_after.version) != new_version:
                raise RuntimeError(
                    f"Active version {active_after.version} != expected new {new_version}"
                )
            served_map = dict(orch.acoustics_ranker.temperature_by_period)
            if {k: round(float(v), 4) for k, v in served_map.items()} != {
                k: round(float(v), 4) for k, v in candidate["temperature_by_period"].items()
            }:
                raise RuntimeError(f"Ranker did not pick up era map: {served_map}")

            # ---- 9. Official new replay + HTTP consistency --------------------
            new_rows, new_raw = replay_pipeline(
                orch, accept_cases, booths_raw, version=f"new_v{new_version}"
            )
            new_metrics = compute_metrics(new_rows, version=f"new_v{new_version}")

            preview_eq = _compare_preview_official(gate_preview_rows, new_rows)
            report["preview_official_consistency"] = preview_eq

            if port is not None:
                new_http_raw = http_replay_all(port, accept_cases, booths_raw)
                http_info["new"] = compare_http_vs_pipeline(new_http_raw, new_raw)
                http_per_case = http_info["new"]["per_case"]
                for row in new_rows:
                    entry = http_per_case.get(row.request_id)
                    if entry:
                        row.http_match = entry["match"]
                        row.http_max_prob_diff = entry["prob_max_abs_diff"]

            if http_check and http_info["new"] is not None and not http_info["new"]["all_match"]:
                raise RuntimeError(
                    f"HTTP/offline scoring mismatch: {http_info['new']['mismatched_request_ids'][:5]}"
                )
            if not preview_eq["all_match"]:
                raise RuntimeError("Candidate preview differs from published pipeline replay")

            decision = "RELEASED"
        except Exception as exc:  # switch integrity failure -> keep/restore old
            switch_info["publish_error"] = f"{type(exc).__name__}: {exc}"
            try:
                active_now = int(orch.vault.get_active_policy().version)
                if active_now > old_version:
                    rb = orch.rollback_policy(
                        target_version=old_version,
                        expected_version=active_now,
                        author="release_auto_rollback",
                    )
                    switch_info["rollback"] = {
                        "version": rb["version"],
                        "target_version": old_version,
                        "rollback_from": rb["rollback_from"],
                        "config_hash": rb["config_hash"],
                    }
            except Exception as rollback_exc:  # pragma: no cover - defensive
                switch_info["rollback_error"] = f"{type(rollback_exc).__name__}: {rollback_exc}"
            decision = "SWITCH_FAILED_KEPT_OLD"
            new_rows = gate_preview_rows
            new_metrics = new_preview_metrics

    # ---- 10. Assemble + write sheet ------------------------------------------
    report["metrics"] = {"old": old_metrics.to_dict(), "new": new_metrics.to_dict()}
    report["paired_nll"] = aggregate_nll_ci(old_rows, new_rows)
    report["nll_bootstrap_ci"] = paired_bootstrap_delta(
        [r.label_nll for r in old_rows if r.label_nll is not None],
        [r.label_nll for r in new_rows if r.label_nll is not None],
    ) if _paired_length_ok(old_rows, new_rows) else {}
    report["switch"] = switch_info
    report["http_consistency"] = http_info
    report["rows_old"] = [r.to_dict() for r in old_rows]
    report["rows_new"] = [r.to_dict() for r in new_rows]
    report["decision"] = decision
    report["markdown_path"] = str(markdown_path)
    report["json_path"] = str(json_path)

    _write_report_files(report, json_path, markdown_path)
    return ReleaseOutcome(
        decision=decision,
        report=report,
        json_path=json_path,
        markdown_path=markdown_path,
        policy_path=policy_path,
        db_path=db_path,
        error=switch_info.get("publish_error"),
    )


def _spec_string(temperature_map: Mapping[str, float]) -> str:
    return ", ".join(f"{p}={float(t):.3f}" for p, t in sorted(temperature_map.items()))


def _paired_length_ok(old_rows: Sequence[Any], new_rows: Sequence[Any]) -> bool:
    old_ids = {r.request_id for r in old_rows}
    return sum(
        1 for r in new_rows
        if r.request_id in old_ids and r.label_nll is not None
    ) >= 2


def _compare_preview_official(
    preview_rows: Sequence[Any], official_rows: Sequence[Any]
) -> dict[str, Any]:
    official_by_id = {r.request_id: r for r in official_rows}
    compared = 0
    max_prob_diff = 0.0
    mismatches: list[str] = []
    for prev in preview_rows:
        off = official_by_id.get(prev.request_id)
        if off is None:
            mismatches.append(f"{prev.request_id}: missing official row")
            continue
        compared += 1
        if bool(prev.ood_rejected) != bool(off.ood_rejected):
            mismatches.append(f"{prev.request_id}: rejection flag differs")
        if prev.rejection_reason != off.rejection_reason:
            mismatches.append(f"{prev.request_id}: rejection reason differs")
        pt = prev.temperature_used
        ot = off.temperature_used
        if pt is None or ot is None or abs(float(pt) - float(ot)) > 1e-9:
            mismatches.append(f"{prev.request_id}: temperature {pt} vs {ot}")
        if prev.label_probability is not None and off.label_probability is not None:
            max_prob_diff = max(
                max_prob_diff, abs(float(prev.label_probability) - float(off.label_probability))
            )
            if abs(float(prev.label_probability) - float(off.label_probability)) > 1e-8:
                mismatches.append(f"{prev.request_id}: label prob differs")
    return {
        "compared": compared,
        "all_match": not mismatches,
        "max_label_prob_abs_diff": max_prob_diff,
        "mismatched_request_ids": mismatches[:20],
    }


def _write_report_files(report: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    write_json_atomic(json_path, report)
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
