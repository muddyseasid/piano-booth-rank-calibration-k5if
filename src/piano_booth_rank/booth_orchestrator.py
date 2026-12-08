"""Top-level pipeline orchestrator wiring all 8 piano booth subpackages."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from piano_booth_rank.acoustics_ranker import AcousticsRankerService
from piano_booth_rank.booth_rank_ledger import BoothRankLedgerService
from piano_booth_rank.conservatory_vault import (
    ConservatoryVaultService,
    PolicyPublishResult,
    PolicySnapshot,
)
from piano_booth_rank.maker_tone_div_mixer import MakerToneDivMixerService
from piano_booth_rank.pianist_ctx_prep import PianistContextParser
from piano_booth_rank.piano_eval_suite import PianoEvalSuiteService
from piano_booth_rank.piano_wal_db import PianoWalDatabase
from piano_booth_rank.tuner_window_rerank import (
    BatchedRerankRequest,
    RerankCandidateInput,
    TunerWindowRerankService,
)
from piano_booth_rank.voicing_welford_norm import VoicingWelfordNormalizer


def default_project_root() -> Path:
    """Resolve repository root relative to src/piano_booth_rank/booth_orchestrator.py."""
    return Path(__file__).resolve().parents[2]


class BoothOrchestrator:
    """Coordinates context prep, Welford norm, acoustics rank, diversity mix, tuner rerank, vault, ledger, and eval."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
        ledger_export_path: str | Path | None = None,
    ) -> None:
        root = default_project_root()
        self.db_path = Path(db_path or os.environ.get("PIANO_BOOTH_DB") or root / "data" / "piano_booth.sqlite3")
        self.policy_path = Path(
            policy_path or os.environ.get("PIANO_POLICY_PATH") or root / "configs" / "conservatory_rank_policy.json"
        )
        self.seed_path = Path(
            seed_path or os.environ.get("PIANO_SEED_PATH") or root / "configs" / "piano_booth_seed.json"
        )
        self.ledger_export_path = Path(
            ledger_export_path or os.environ.get("PIANO_LEDGER_EXPORT") or root / "data" / "ledger_export.json"
        )

        initial_policy = json.loads(self.policy_path.read_text(encoding="utf-8"))
        seed_doc = json.loads(self.seed_path.read_text(encoding="utf-8"))
        self.default_booths_raw: list[dict[str, Any]] = list(seed_doc.get("booths", []))

        self.db = PianoWalDatabase(self.db_path)
        self.vault = ConservatoryVaultService(self.db, initial_policy=initial_policy)
        active = self.vault.get_active_policy()

        self.ctx_parser = PianistContextParser()
        self.welford_norm = VoicingWelfordNormalizer()
        self.acoustics_ranker = AcousticsRankerService(
            config_hash=active.config_hash,
            policy_version=active.version,
            temperature=float(active.payload["temperature"]),
            ood_free_energy_threshold=float(active.payload["ood_free_energy_threshold"]),
            min_domain_coverage=float(active.payload["min_domain_coverage"]),
        )
        self.div_mixer = MakerToneDivMixerService(
            default_window_size=int(active.payload["tone_window_size"]),
            default_max_same_maker=int(active.payload["max_same_maker_per_window"]),
        )
        self.tuner_reranker = TunerWindowRerankService(
            config_hash=active.config_hash,
            policy_version=active.version,
            half_life_hours=float(active.payload["tuner_decay_half_life_hours"]),
            maintenance_windows=active.payload.get("maintenance_windows", []),
        )
        self.ledger = BoothRankLedgerService(
            self.db,
            config_hash=active.config_hash,
            policy_version=active.version,
        )
        self.eval_suite = PianoEvalSuiteService()

        # Register the 3 downstream cache subscribers on conservatory_vault
        self.vault.register_subscriber("acoustics_ranker", self.acoustics_ranker)
        self.vault.register_subscriber("tuner_window_rerank", self.tuner_reranker)
        self.vault.register_subscriber("booth_rank_ledger", self.ledger)

    def run_rank_pipeline(
        self,
        request_payload: Mapping[str, Any],
        *,
        booths_raw: Sequence[Mapping[str, Any]] | None = None,
        record_ledger: bool = True,
    ) -> dict[str, Any]:
        """Execute end-to-end context prep, Welford norm, LogSumExp rank, diversity mix, and tuner rerank."""
        active = self.vault.get_active_policy()
        context = self.ctx_parser.parse_context(request_payload)
        booths = self.ctx_parser.parse_booths(booths_raw if booths_raw is not None else self.default_booths_raw)
        norm_report = self.welford_norm.fit_transform(booths)
        rank_result = self.acoustics_ranker.score_booths(context, booths, norm_report)

        if rank_result.ood_rejected:
            ledger_entry = None
            if record_ledger:
                ledger_entry = self.ledger.append_event(
                    event_type="OOD_REJECTED",
                    request_id=context.request_id,
                    config_hash=active.config_hash,
                    payload={
                        "rejection_reason": rank_result.rejection_reason,
                        "free_energy": None if rank_result.free_energy == float("inf") else rank_result.free_energy,
                        "domain_coverage": context.diagnostics.domain_coverage,
                    },
                )
            return {
                "request_id": context.request_id,
                "config_hash": active.config_hash,
                "policy_version": active.version,
                "temperature": rank_result.temperature,
                "temperature_by_period": dict(
                    self.acoustics_ranker.temperature_by_period
                ),
                "ood_rejected": True,
                "rejection_reason": rank_result.rejection_reason,
                "free_energy": None if rank_result.free_energy == float("inf") else rank_result.free_energy,
                "diagnostic_codes": list(rank_result.diagnostic_codes),
                "ranked_booths": [],
                "diversified_booths": [],
                "final_booths": [],
                "excluded_booths": [],
                "ledger_entry_hash": ledger_entry.entry_hash if ledger_entry else None,
            }

        diversified = self.div_mixer.diversify(
            rank_result.ranked_booths,
            active.payload["maker_target_ratios"],
            window_size=int(active.payload["tone_window_size"]),
            max_same_maker_per_window=int(active.payload["max_same_maker_per_window"]),
        )
        tuner_result = self.tuner_reranker.rerank_single(
            request_id=context.request_id,
            slot_start_min=context.slot_start_min,
            slot_end_min=context.slot_end_min,
            candidates=diversified.items,
        )

        ledger_entry = None
        if record_ledger:
            ledger_entry = self.ledger.append_event(
                event_type="BOOTH_RANKED",
                request_id=context.request_id,
                config_hash=active.config_hash,
                payload={
                    "top_booth": tuner_result.kept_booths[0].booth_id if tuner_result.kept_booths else None,
                    "kept_count": len(tuner_result.kept_booths),
                    "excluded_count": len(tuner_result.excluded_booths),
                    "quota_conserved": diversified.quota_allocation.conserved,
                },
            )

        return {
            "request_id": context.request_id,
            "config_hash": active.config_hash,
            "policy_version": active.version,
            "temperature": rank_result.temperature,
            "temperature_by_period": dict(self.acoustics_ranker.temperature_by_period),
            "ood_rejected": False,
            "rejection_reason": None,
            "log_sum_exp": rank_result.log_sum_exp,
            "free_energy": rank_result.free_energy,
            "cache_hit": rank_result.cache_hit,
            "welford_constant_features": list(norm_report.constant_features),
            "quota_allocation": asdict(diversified.quota_allocation),
            "ranked_booths": [asdict(item) for item in rank_result.ranked_booths],
            "diversified_booths": [asdict(item) for item in diversified.items],
            "final_booths": [asdict(item) for item in tuner_result.kept_booths],
            "excluded_booths": [asdict(item) for item in tuner_result.excluded_booths],
            "diagnostic_codes": list(
                dict.fromkeys(
                    list(rank_result.diagnostic_codes)
                    + list(diversified.diagnostic_codes)
                    + list(tuner_result.diagnostic_codes)
                )
            ),
            "ledger_entry_hash": ledger_entry.entry_hash if ledger_entry else None,
        }

    def diversify_candidates(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        total_slots: int | None = None,
        target_ratios: Mapping[str, float] | None = None,
        window_size: int | None = None,
        max_same_maker_per_window: int | None = None,
    ) -> dict[str, Any]:
        """Run maker quota conservation and sliding-window diversification directly."""
        active = self.vault.get_active_policy()
        ratios = target_ratios or active.payload["maker_target_ratios"]
        schedule = self.div_mixer.diversify(
            candidates,
            ratios,
            total_slots=total_slots,
            window_size=window_size or int(active.payload["tone_window_size"]),
            max_same_maker_per_window=max_same_maker_per_window or int(active.payload["max_same_maker_per_window"]),
        )
        return {
            "config_hash": active.config_hash,
            "quota_allocation": asdict(schedule.quota_allocation),
            "window_size": schedule.window_size,
            "max_same_maker_per_window": schedule.max_same_maker_per_window,
            "consecutive_same_maker_count": schedule.consecutive_same_maker_count,
            "consecutive_same_tone_count": schedule.consecutive_same_tone_count,
            "distinct_makers": schedule.distinct_makers,
            "items": [asdict(x) for x in schedule.items],
            "diagnostic_codes": list(schedule.diagnostic_codes),
        }

    def filter_tuner_windows(
        self,
        *,
        request_id: str,
        slot_start_min: int,
        slot_end_min: int,
        candidates: Sequence[Mapping[str, Any]],
        override_windows: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Run half-open tuner maintenance window filtering and stability decay rerank."""
        result = self.tuner_reranker.rerank_single(
            request_id=request_id,
            slot_start_min=slot_start_min,
            slot_end_min=slot_end_min,
            candidates=candidates,
            override_windows=override_windows,
        )
        return asdict(result)

    def get_policy_state(self) -> dict[str, Any]:
        """Return active policy snapshot, version history, and downstream cache states."""
        active = self.vault.get_active_policy()
        versions = self.vault.list_versions()
        return {
            "active_version": active.version,
            "policy_name": active.policy_name,
            "config_hash": active.config_hash,
            "payload": dict(active.payload),
            "version_count": len(versions),
            "versions": [
                {
                    "version": v.version,
                    "policy_name": v.policy_name,
                    "config_hash": v.config_hash,
                    "author": v.author,
                    "rollback_from": v.rollback_from,
                    "created_at": v.created_at,
                }
                for v in versions
            ],
            "downstream_caches": {
                "acoustics_ranker": {
                    "config_hash": self.acoustics_ranker.config_hash,
                    "invalidation_count": self.acoustics_ranker.invalidation_count,
                    "cache_size": self.acoustics_ranker.cache_size,
                },
                "tuner_window_rerank": {
                    "config_hash": self.tuner_reranker.config_hash,
                    "invalidation_count": self.tuner_reranker.invalidation_count,
                    "half_life_hours": self.tuner_reranker.half_life_hours,
                },
                "booth_rank_ledger": {
                    "config_hash": self.ledger.config_hash,
                    "invalidation_count": self.ledger.invalidation_count,
                    "summary_cached": self.ledger.summary_cache is not None,
                },
            },
        }

    def publish_policy(
        self,
        new_policy: Mapping[str, Any],
        *,
        expected_version: int,
        author: str = "conservatory_admin",
    ) -> dict[str, Any]:
        """Publish a new policy version and log the transition to the hash-chained ledger."""
        res = self.vault.publish_policy(new_policy, expected_version=expected_version, author=author)
        return self._record_policy_event("POLICY_PUBLISHED", res)

    def rollback_policy(
        self,
        *,
        target_version: int,
        expected_version: int,
        author: str = "conservatory_admin",
    ) -> dict[str, Any]:
        """Roll back to a prior policy version and log the transition to the ledger."""
        res = self.vault.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
            author=author,
        )
        return self._record_policy_event("POLICY_ROLLED_BACK", res)

    def run_eval_suite(self, cases_raw: Sequence[Mapping[str, Any]], *, k: int = 3) -> dict[str, Any]:
        """Evaluate ranking and diversity metrics over offline evaluation cases."""
        summary = self.eval_suite.evaluate_cases(cases_raw, k=k)
        return asdict(summary)

    def get_ledger_chain(self, *, export_atomic: bool = False) -> dict[str, Any]:
        """Retrieve ledger entries, full SHA-256 verification status, and optional atomic export."""
        verification = self.ledger.verify_chain()
        entries = self.ledger.list_entries()
        export_info = None
        if export_atomic:
            export_info = asdict(self.ledger.export_atomic_json(self.ledger_export_path))
        return {
            "config_hash": self.ledger.config_hash,
            "verification": asdict(verification),
            "entries": [asdict(e) for e in entries],
            "export": export_info,
        }

    def check_batch_invariance(
        self,
        requests_payloads: Sequence[Mapping[str, Any]],
        booths_raw: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compare single-request reranking vs padded mixed-length batch reranking."""
        booths = self.ctx_parser.parse_booths(booths_raw if booths_raw is not None else self.default_booths_raw)
        batched_reqs: list[BatchedRerankRequest] = []
        single_results = []

        for idx, req_raw in enumerate(requests_payloads):
            ctx = self.ctx_parser.parse_context(req_raw)
            norm = self.welford_norm.fit_transform(booths)
            rank = self.acoustics_ranker.score_booths(ctx, booths, norm)
            valid_cands = [
                RerankCandidateInput(
                    booth_id=item.booth_id,
                    maker=item.maker,
                    tone_family=item.tone_family,
                    base_score=item.raw_logit,
                    hours_since_tuning=item.hours_since_tuning,
                    valid_mask=True,
                )
                for item in rank.ranked_booths
            ]
            single = self.tuner_reranker.rerank_single(
                request_id=ctx.request_id,
                slot_start_min=ctx.slot_start_min,
                slot_end_min=ctx.slot_end_min,
                candidates=valid_cands,
            )
            single_results.append(single)

            # Append variable-length dummy padded rows with valid_mask=False
            pad_count = (idx * 3) + 2
            padded = list(valid_cands) + [
                RerankCandidateInput(
                    booth_id=f"PAD-{idx}-{p}",
                    maker="steinway",
                    tone_family="warm_orchestral",
                    base_score=999.0,
                    hours_since_tuning=0.0,
                    valid_mask=False,
                )
                for p in range(pad_count)
            ]
            batched_reqs.append(
                BatchedRerankRequest(
                    request_id=ctx.request_id,
                    slot_start_min=ctx.slot_start_min,
                    slot_end_min=ctx.slot_end_min,
                    candidates=tuple(padded),
                )
            )

        batch_results = self.tuner_reranker.rerank_batch(batched_reqs)
        max_abs_diff = 0.0
        for s_res, b_res in zip(single_results, batch_results):
            for s_item, b_item in zip(s_res.kept_booths, b_res.kept_booths):
                max_abs_diff = max(max_abs_diff, abs(s_item.final_score - b_item.final_score))

        return {
            "request_count": len(requests_payloads),
            "max_abs_diff": max_abs_diff,
            "invariant_within_1e_6": max_abs_diff < 1e-6,
        }

    def _record_policy_event(self, event_type: str, res: PolicyPublishResult) -> dict[str, Any]:
        snap: PolicySnapshot = res.snapshot
        entry = self.ledger.append_event(
            event_type=event_type,
            request_id=f"POLICY-V{snap.version}",
            config_hash=snap.config_hash,
            payload={
                "version": snap.version,
                "policy_name": snap.policy_name,
                "author": snap.author,
                "rollback_from": snap.rollback_from,
                "invalidated": [r.subscriber_name for r in res.invalidated_subscribers],
            },
        )
        return {
            "version": snap.version,
            "policy_name": snap.policy_name,
            "config_hash": snap.config_hash,
            "rollback_from": snap.rollback_from,
            "invalidated_subscribers": [asdict(r) for r in res.invalidated_subscribers],
            "ledger_entry_hash": entry.entry_hash,
        }
