"""Half-open tuner maintenance filtering and batch-invariant tuning decay reranker."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from piano_booth_rank.maker_tone_div_mixer.contracts import DiversifiedBoothItem

from .contracts import (
    BatchedRerankRequest,
    ExcludedBoothRecord,
    MaintenanceWindow,
    RerankCandidateInput,
    RerankedBoothOutput,
    TunerRerankResult,
)


class TunerWindowRerankService:
    """Excludes booths in [start, end) tuner windows and applies batch-invariant decay."""

    def __init__(
        self,
        *,
        config_hash: str = "bootstrap",
        policy_version: int = 1,
        half_life_hours: float = 72.0,
        stability_gain: float = 1.8,
        maintenance_windows: Sequence[MaintenanceWindow | Mapping[str, Any]] = (),
    ) -> None:
        self._config_hash = config_hash
        self._policy_version = policy_version
        self._half_life_hours = max(1.0, float(half_life_hours))
        self._stability_gain = float(stability_gain)
        self._windows: tuple[MaintenanceWindow, ...] = tuple(
            self._coerce_window(w) for w in maintenance_windows
        )
        self._window_index_by_booth: dict[str, tuple[MaintenanceWindow, ...]] = {}
        self._rebuild_window_index()
        self.invalidation_count = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def half_life_hours(self) -> float:
        return self._half_life_hours

    @property
    def maintenance_windows(self) -> tuple[MaintenanceWindow, ...]:
        return self._windows

    def invalidate_cache(
        self,
        *,
        new_config_hash: str,
        policy_version: int,
        policy_payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Refresh cached maintenance windows and decay half-life on vault policy updates."""
        self._config_hash = new_config_hash
        self._policy_version = policy_version
        if policy_payload:
            if "tuner_decay_half_life_hours" in policy_payload:
                self._half_life_hours = max(1.0, float(policy_payload["tuner_decay_half_life_hours"]))
            if "maintenance_windows" in policy_payload:
                raw_windows = policy_payload.get("maintenance_windows") or ()
                self._windows = tuple(self._coerce_window(w) for w in raw_windows)
                self._rebuild_window_index()
        self.invalidation_count += 1

    @staticmethod
    def intervals_overlap_half_open(
        slot_start: int,
        slot_end: int,
        win_start: int,
        win_end: int,
    ) -> bool:
        """Check strict half-open overlap between [slot_start, slot_end) and [win_start, win_end)."""
        if slot_start >= slot_end or win_start >= win_end:
            return False
        return slot_start < win_end and win_start < slot_end

    def tuning_stability_factor(self, hours_since_tuning: float) -> float:
        """Compute bounded tuning stability decay factor in [0.35, 1.0]."""
        hours = max(0.0, float(hours_since_tuning))
        decay = math.exp(-math.log(2.0) * hours / self._half_life_hours)
        return 0.35 + 0.65 * decay

    def rerank_single(
        self,
        *,
        request_id: str,
        slot_start_min: int,
        slot_end_min: int,
        candidates: Sequence[RerankCandidateInput | DiversifiedBoothItem | Mapping[str, Any]],
        override_windows: Sequence[MaintenanceWindow | Mapping[str, Any]] | None = None,
    ) -> TunerRerankResult:
        """Filter and rerank candidates for one request independently of any batch context."""
        if slot_start_min >= slot_end_min:
            raise ValueError(f"Booking slot must satisfy start < end: [{slot_start_min}, {slot_end_min})")

        win_map = self._resolve_window_map(override_windows)
        coerced = [self._coerce_candidate(item) for item in candidates]

        kept_rows: list[tuple[RerankCandidateInput, float, float]] = []
        excluded: list[ExcludedBoothRecord] = []

        for cand in coerced:
            if not cand.valid_mask:
                continue
            booth_windows = win_map.get(cand.booth_id, ())
            matched_win = next(
                (
                    win
                    for win in booth_windows
                    if self.intervals_overlap_half_open(
                        slot_start_min,
                        slot_end_min,
                        win.start_min,
                        win.end_min,
                    )
                ),
                None,
            )
            if matched_win is not None:
                excluded.append(
                    ExcludedBoothRecord(
                        booth_id=cand.booth_id,
                        window_id=matched_win.window_id,
                        window_range=(matched_win.start_min, matched_win.end_min),
                        reason_code="TUNER_MAINTENANCE_EXCLUDED",
                    )
                )
                continue

            factor = self.tuning_stability_factor(cand.hours_since_tuning)
            final_score = float(cand.base_score) + self._stability_gain * factor
            kept_rows.append((cand, factor, final_score))

        kept_rows.sort(key=lambda row: (-row[2], row[0].booth_id))
        kept_booths = tuple(
            RerankedBoothOutput(
                booth_id=cand.booth_id,
                maker=cand.maker,
                tone_family=cand.tone_family,
                base_score=round(float(cand.base_score), 8),
                tuning_stability_factor=round(factor, 10),
                final_score=round(final_score, 10),
                hours_since_tuning=cand.hours_since_tuning,
                rerank_position=idx + 1,
            )
            for idx, (cand, factor, final_score) in enumerate(kept_rows)
        )

        diag_codes = ["TUNER_MAINTENANCE_EXCLUDED"] if excluded else []
        if not kept_booths:
            diag_codes.append("ALL_BOOTHS_IN_MAINTENANCE")

        return TunerRerankResult(
            request_id=request_id,
            config_hash=self._config_hash,
            slot_start_min=slot_start_min,
            slot_end_min=slot_end_min,
            half_life_hours=self._half_life_hours,
            kept_booths=kept_booths,
            excluded_booths=tuple(excluded),
            diagnostic_codes=tuple(diag_codes),
        )

    def rerank_batch(
        self,
        batch_requests: Sequence[BatchedRerankRequest],
        override_windows: Sequence[MaintenanceWindow | Mapping[str, Any]] | None = None,
    ) -> list[TunerRerankResult]:
        """Rerank a mixed-length padded batch with strict per-request state isolation."""
        results: list[TunerRerankResult] = []
        for req in batch_requests:
            # Evaluate each request solely from its valid_mask=True candidates
            valid_only = [cand for cand in req.candidates if cand.valid_mask]
            results.append(
                self.rerank_single(
                    request_id=req.request_id,
                    slot_start_min=req.slot_start_min,
                    slot_end_min=req.slot_end_min,
                    candidates=valid_only,
                    override_windows=override_windows,
                )
            )
        return results

    def _rebuild_window_index(self) -> None:
        index: dict[str, list[MaintenanceWindow]] = {}
        for win in self._windows:
            index.setdefault(win.booth_id, []).append(win)
        self._window_index_by_booth = {
            booth_id: tuple(sorted(items, key=lambda w: (w.start_min, w.end_min, w.window_id)))
            for booth_id, items in index.items()
        }

    def _resolve_window_map(
        self,
        override_windows: Sequence[MaintenanceWindow | Mapping[str, Any]] | None,
    ) -> dict[str, tuple[MaintenanceWindow, ...]]:
        if override_windows is None:
            return self._window_index_by_booth
        index: dict[str, list[MaintenanceWindow]] = {}
        for raw in override_windows:
            win = self._coerce_window(raw)
            index.setdefault(win.booth_id, []).append(win)
        return {
            booth_id: tuple(sorted(items, key=lambda w: (w.start_min, w.end_min, w.window_id)))
            for booth_id, items in index.items()
        }

    @staticmethod
    def _coerce_window(raw: MaintenanceWindow | Mapping[str, Any]) -> MaintenanceWindow:
        if isinstance(raw, MaintenanceWindow):
            if raw.start_min >= raw.end_min:
                raise ValueError(f"Maintenance window requires start_min < end_min: {raw.window_id}")
            return raw
        start_min = int(raw["start_min"])
        end_min = int(raw["end_min"])
        window_id = str(raw["window_id"])
        if start_min >= end_min:
            raise ValueError(f"Maintenance window requires start_min < end_min: {window_id}")
        return MaintenanceWindow(
            window_id=window_id,
            booth_id=str(raw["booth_id"]),
            start_min=start_min,
            end_min=end_min,
            technician=str(raw.get("technician", "staff_tuner")),
            task=str(raw.get("task", "voicing")),
        )

    @staticmethod
    def _coerce_candidate(
        item: RerankCandidateInput | DiversifiedBoothItem | Mapping[str, Any],
    ) -> RerankCandidateInput:
        if isinstance(item, RerankCandidateInput):
            return item
        if isinstance(item, DiversifiedBoothItem):
            return RerankCandidateInput(
                booth_id=item.booth_id,
                maker=item.maker,
                tone_family=item.tone_family,
                base_score=item.base_score,
                hours_since_tuning=item.hours_since_tuning,
                valid_mask=True,
            )
        return RerankCandidateInput(
            booth_id=str(item.get("booth_id", "")),
            maker=str(item.get("maker", "")).lower(),
            tone_family=str(item.get("tone_family", "warm_orchestral")),
            base_score=float(item.get("base_score", item.get("raw_logit", item.get("score", 0.0)))),
            hours_since_tuning=max(0.0, float(item.get("hours_since_tuning", 24.0))),
            valid_mask=bool(item.get("valid_mask", True)),
        )
