"""Command-line interface for piano_booth_rank operations and diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from piano_booth_rank.booth_orchestrator import BoothOrchestrator, default_project_root
from piano_booth_rank.conservatory_vault import StalePolicyVersionError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="piano_booth_rank.cli",
        description="Conservatory grand piano practice booth ranking and tuning policy CLI",
    )
    parser.add_argument("--db", help="Optional SQLite database path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run full conservatory ranking, policy rotation, and ledger demo")
    sub.add_parser("degraded", help="Run dirty-data, OOD, boundary-window, and stale-version checks")

    rank_p = sub.add_parser("rank", help="Rank booths for a reservation request JSON")
    rank_p.add_argument("--input", help="Path to JSON request file")
    rank_p.add_argument("--request-id", default="REQ-CLI-001")
    rank_p.add_argument("--period", default="romantic")
    rank_p.add_argument("--maker", default="steinway")
    rank_p.add_argument("--pedal", default="0.85")
    rank_p.add_argument("--rt60", type=float, default=0.95)
    rank_p.add_argument("--stc", type=float, default=60.0)
    rank_p.add_argument("--slot-start", type=int, default=600)
    rank_p.add_argument("--slot-end", type=int, default=660)

    policy_p = sub.add_parser("policy", help="Inspect, publish, or rollback policy versions")
    policy_p.add_argument("action", choices=["state", "publish", "rollback"])
    policy_p.add_argument("--file", help="Policy JSON path for publish")
    policy_p.add_argument("--expected-version", type=int, help="Optimistic lock expected version")
    policy_p.add_argument("--target-version", type=int, help="Target version for rollback")

    eval_p = sub.add_parser("eval", help="Run offline NDCG@k, MRR, and diversity evaluation")
    eval_p.add_argument(
        "--cases",
        default=str(default_project_root() / "sample_data" / "piano_eval_cases.json"),
        help="Path to evaluation cases JSON",
    )
    eval_p.add_argument("--k", type=int, default=3)

    cal_p = sub.add_parser(
        "calibrate-release",
        help="Fit era-grouped calibration temperatures on annotated requests and emit the version-switch sheet",
    )
    cal_p.add_argument(
        "--dataset",
        default=str(default_project_root() / "sample_data" / "calibration_annotated_requests.json"),
        help="Annotated calibration/acceptance requests JSON",
    )
    cal_p.add_argument("--out-dir", default=str(default_project_root() / "reports"))
    cal_p.add_argument(
        "--db",
        default=argparse.SUPPRESS,
        help="SQLite release DB (defaults to data/calibration_release.sqlite3)",
    )
    cal_p.add_argument("--seed", type=int, default=20261208)
    cal_p.add_argument("--n-boot", type=int, default=120, help="Bootstrap replicates per era")
    cal_p.add_argument("--cv-folds", type=int, default=3)
    cal_p.add_argument("--cv-repeats", type=int, default=4)
    cal_p.add_argument("--author", default="calibration_release_bot")
    cal_p.add_argument("--no-http-check", action="store_true", help="Skip live HTTP replay consistency check")
    cal_p.add_argument("--no-publish", action="store_true", help="Evaluate and gate without publishing")

    return parser


def _run_demo(db_path: str | None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="piano_demo_") as tmp_dir:
        tmp = Path(tmp_dir)
        orch = BoothOrchestrator(
            db_path=db_path or (tmp / "demo.sqlite3"),
            ledger_export_path=tmp / "ledger_export.json",
        )
        req = {
            "request_id": "REQ-DEMO-ROMANTIC",
            "repertoire_period": "浪漫派",
            "pedal_sensitivity": "high",
            "preferred_maker": "施坦威",
            "target_rt60_sec": 0.98,
            "min_isolation_stc": 60.0,
            "slot_start_min": 550,
            "slot_end_min": 610,
            "query_text": "浪漫派 施坦威 音乐会大三角 延音踏板细腻",
        }
        ranked = orch.run_rank_pipeline(req)

        active = orch.vault.get_active_policy()
        updated_policy = dict(active.payload)
        updated_policy["temperature"] = 1.35
        published = orch.publish_policy(updated_policy, expected_version=active.version, author="demo_cli")
        rolled_back = orch.rollback_policy(
            target_version=1,
            expected_version=published["version"],
            author="demo_cli",
        )
        ledger = orch.get_ledger_chain(export_atomic=True)
        return {
            "status": "ok",
            "mode": "demo",
            "ranked_top3": [b["booth_id"] for b in ranked["final_booths"][:3]],
            "excluded_by_tuner": ranked["excluded_booths"],
            "quota_conserved": ranked["quota_allocation"]["conserved"],
            "published_version": published["version"],
            "rolled_back_version": rolled_back["version"],
            "ledger_valid": ledger["verification"]["valid"],
            "ledger_entries": ledger["verification"]["total_entries"],
            "atomic_export": ledger["export"]["export_path"],
        }


def _run_degraded(db_path: str | None) -> dict[str, Any]:
    root = default_project_root()
    dirty_candidates = json.loads((root / "sample_data" / "pianist_candidates_dirty.json").read_text(encoding="utf-8"))
    dirty_windows = json.loads((root / "sample_data" / "tuner_windows_dirty.json").read_text(encoding="utf-8"))
    eval_doc = json.loads((root / "sample_data" / "piano_eval_cases.json").read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="piano_degraded_") as tmp_dir:
        tmp = Path(tmp_dir)
        orch = BoothOrchestrator(
            db_path=db_path or (tmp / "degraded.sqlite3"),
            ledger_export_path=tmp / "degraded_ledger.json",
        )
        sc1 = dirty_candidates["scenarios"][0]
        welford_res = orch.run_rank_pipeline(sc1["request"], booths_raw=sc1["booths"])

        sc2 = dirty_candidates["scenarios"][1]
        ood_res = orch.run_rank_pipeline(sc2["ood_request"])
        lse_val = orch.acoustics_ranker.shifted_logsumexp(sc2["extreme_logits"], sc2["temperature"])
        probs_val = orch.acoustics_ranker.shifted_softmax(sc2["extreme_logits"], sc2["temperature"])

        probe_allow = dirty_windows["probe_requests"][0]
        probe_overlap = dirty_windows["probe_requests"][1]
        cand_list = [
            {
                "booth_id": "BOOTH-A01",
                "maker": "steinway",
                "tone_family": "warm_orchestral",
                "base_score": 2.4,
                "hours_since_tuning": 14.0,
            },
            {
                "booth_id": "BOOTH-B02",
                "maker": "bosendorfer",
                "tone_family": "viennese_dark",
                "base_score": 2.1,
                "hours_since_tuning": 96.0,
            },
        ]
        boundary_allow = orch.filter_tuner_windows(
            request_id=probe_allow["request_id"],
            slot_start_min=probe_allow["slot_start_min"],
            slot_end_min=probe_allow["slot_end_min"],
            candidates=cand_list,
            override_windows=dirty_windows["maintenance_windows"],
        )
        boundary_overlap = orch.filter_tuner_windows(
            request_id=probe_overlap["request_id"],
            slot_start_min=probe_overlap["slot_start_min"],
            slot_end_min=probe_overlap["slot_end_min"],
            candidates=cand_list,
            override_windows=dirty_windows["maintenance_windows"],
        )

        batch_inv = orch.check_batch_invariance([sc1["request"], {**sc1["request"], "request_id": "REQ-DIRTY-002"}])

        stale_rejected = False
        try:
            active = orch.vault.get_active_policy()
            orch.publish_policy(dict(active.payload), expected_version=active.version + 99)
        except StalePolicyVersionError:
            stale_rejected = True

        eval_res = orch.run_eval_suite(eval_doc["cases"], k=int(eval_doc.get("k", 3)))

        return {
            "status": "ok",
            "mode": "degraded",
            "welford_constant_features": welford_res["welford_constant_features"],
            "ood_rejected": ood_res["ood_rejected"],
            "ood_reason": ood_res["rejection_reason"],
            "extreme_lse": round(lse_val, 6),
            "extreme_softmax_sum": round(sum(probs_val), 8),
            "half_open_exact_boundary_kept": [b["booth_id"] for b in boundary_allow["kept_booths"]],
            "half_open_overlap_excluded": [b["booth_id"] for b in boundary_overlap["excluded_booths"]],
            "batch_invariance": batch_inv,
            "stale_version_rejected": stale_rejected,
            "eval_bucket_counts": eval_res["bucket_counts"],
        }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(_run_demo(args.db), ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        print(json.dumps(_run_degraded(args.db), ensure_ascii=False, indent=2))
        return 0

    if args.command == "calibrate-release":
        from piano_booth_rank.calibration_release import run_release

        outcome = run_release(
            dataset_path=args.dataset,
            out_dir=args.out_dir,
            db_path=getattr(args, "db", None),
            publish=not args.no_publish,
            http_check=not args.no_http_check,
            n_boot=args.n_boot,
            cv_folds=args.cv_folds,
            cv_repeats=args.cv_repeats,
            seed=args.seed,
            author=args.author,
        )
        gate = outcome.report.get("gate", {})
        metrics = outcome.report.get("metrics", {})
        http_new = outcome.report.get("http_consistency", {}).get("new")
        summary = {
            "status": "ok",
            "decision": outcome.decision,
            "json_report": str(outcome.json_path),
            "markdown_sheet": str(outcome.markdown_path),
            "policy": str(outcome.policy_path) if outcome.policy_path else None,
            "db": str(outcome.db_path) if outcome.db_path else None,
            "switch_error": outcome.error,
            "gate_passed": gate.get("passed"),
            "frr_old": gate.get("frr_old"),
            "frr_new": gate.get("frr_new"),
            "old_mean_label_nll": metrics.get("old", {}).get("mean_label_nll"),
            "new_mean_label_nll": metrics.get("new", {}).get("mean_label_nll"),
            "http_new_all_match": None if http_new is None else http_new.get("all_match"),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if outcome.decision in ("RELEASED", "DRY_RUN_PASSED") else 2

    orch = BoothOrchestrator(db_path=args.db)

    if args.command == "rank":
        if args.input:
            req_payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            req_payload = {
                "request_id": args.request_id,
                "repertoire_period": args.period,
                "preferred_maker": args.maker,
                "pedal_sensitivity": args.pedal,
                "target_rt60_sec": args.rt60,
                "min_isolation_stc": args.stc,
                "slot_start_min": args.slot_start,
                "slot_end_min": args.slot_end,
            }
        result = orch.run_rank_pipeline(req_payload)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy":
        if args.action == "state":
            print(json.dumps(orch.get_policy_state(), ensure_ascii=False, indent=2))
            return 0
        if args.expected_version is None:
            parser.error("--expected-version is required for publish and rollback")
        if args.action == "publish":
            if not args.file:
                parser.error("--file is required for policy publish")
            new_pol = json.loads(Path(args.file).read_text(encoding="utf-8"))
            res = orch.publish_policy(new_pol, expected_version=args.expected_version)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if args.target_version is None:
            parser.error("--target-version is required for policy rollback")
        res = orch.rollback_policy(
            target_version=args.target_version,
            expected_version=args.expected_version,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval":
        doc = json.loads(Path(args.cases).read_text(encoding="utf-8"))
        summary = orch.run_eval_suite(doc["cases"], k=int(args.k or doc.get("k", 3)))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
