"""Sliding-window tone diversification and Hamilton largest-remainder quota mixer."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR
from typing import Any, Mapping, Sequence

from piano_booth_rank.acoustics_ranker.contracts import RankedBoothScore

from .contracts import (
    DiversifiedBoothItem,
    DiversifiedSchedule,
    MAKER_TONE_FAMILIES,
    MakerQuotaAllocation,
)


class MakerToneDivMixerService:
    """Diversifies ranked grand piano booths across makers and tone families."""

    def __init__(
        self,
        default_window_size: int = 3,
        default_max_same_maker: int = 1,
    ) -> None:
        self.default_window_size = max(2, int(default_window_size))
        self.default_max_same_maker = max(1, int(default_max_same_maker))

    def allocate_quotas(
        self,
        total_slots: int,
        target_ratios: Mapping[str, float],
        available_by_maker: Mapping[str, int] | None = None,
    ) -> MakerQuotaAllocation:
        """Allocate integer maker quotas summing strictly to total_slots via largest remainder."""
        if total_slots < 0:
            raise ValueError("total_slots must be non-negative")
        if not target_ratios:
            raise ValueError("target_ratios cannot be empty")
        if total_slots == 0:
            empty_q = {maker: 0 for maker in target_ratios}
            empty_r = {maker: 0.0 for maker in target_ratios}
            return MakerQuotaAllocation(
                total_slots=0,
                quotas=empty_q,
                remainders=empty_r,
                conserved=True,
            )

        dec_ratios = {maker: Decimal(repr(max(0.0, float(val)))) for maker, val in target_ratios.items()}
        ratio_sum = sum(dec_ratios.values())
        if ratio_sum <= Decimal("0"):
            raise ValueError("Sum of target_ratios must be positive")

        if available_by_maker is not None:
            total_avail = sum(max(0, available_by_maker.get(m, 0)) for m in dec_ratios)
            effective_total = min(total_slots, total_avail)
        else:
            effective_total = total_slots

        quotas: dict[str, int] = {}
        remainders: dict[str, Decimal] = {}
        for maker, ratio in dec_ratios.items():
            exact = (Decimal(effective_total) * ratio) / ratio_sum
            floor_val = int(exact.to_integral_value(rounding=ROUND_FLOOR))
            if available_by_maker is not None:
                cap = max(0, available_by_maker.get(maker, 0))
                floor_val = min(floor_val, cap)
            quotas[maker] = floor_val
            remainders[maker] = exact - Decimal(floor_val)

        remaining = effective_total - sum(quotas.values())
        order = sorted(
            dec_ratios.keys(),
            key=lambda m: (-remainders[m], m),
        )
        while remaining > 0:
            progressed = False
            for maker in order:
                if remaining == 0:
                    break
                if available_by_maker is not None and quotas[maker] >= max(0, available_by_maker.get(maker, 0)):
                    continue
                quotas[maker] += 1
                remaining -= 1
                progressed = True
            if not progressed:
                break

        conserved = sum(quotas.values()) == effective_total
        if not conserved:
            raise AssertionError(
                f"Quota conservation violated: sum={sum(quotas.values())} != effective_total={effective_total}"
            )
        return MakerQuotaAllocation(
            total_slots=effective_total,
            quotas=quotas,
            remainders={m: round(float(r), 8) for m, r in remainders.items()},
            conserved=conserved,
        )

    def diversify(
        self,
        candidates: Sequence[RankedBoothScore | Mapping[str, Any]],
        target_ratios: Mapping[str, float],
        *,
        total_slots: int | None = None,
        window_size: int | None = None,
        max_same_maker_per_window: int | None = None,
    ) -> DiversifiedSchedule:
        """Reorder ranked booths to enforce maker quotas and sliding-window tone diversity."""
        win = max(2, int(window_size or self.default_window_size))
        max_per_win = max(1, int(max_same_maker_per_window or self.default_max_same_maker))
        normalized = [self._coerce_candidate(item) for item in candidates]
        normalized.sort(key=lambda x: (-x["score"], x["booth_id"]))

        slots = len(normalized) if total_slots is None else min(len(normalized), max(0, int(total_slots)))
        avail_counts: dict[str, int] = {maker: 0 for maker in target_ratios}
        for item in normalized:
            avail_counts[item["maker"]] = avail_counts.get(item["maker"], 0) + 1

        expanded_ratios = dict(target_ratios)
        for maker in avail_counts:
            if maker not in expanded_ratios:
                expanded_ratios[maker] = 0.0

        allocation = self.allocate_quotas(slots, expanded_ratios, available_by_maker=avail_counts)
        remaining_quota = dict(allocation.quotas)
        pool = list(normalized)
        selected: list[DiversifiedBoothItem] = []
        relaxed_picks = 0

        while pool and len(selected) < allocation.total_slots:
            recent = selected[-(win - 1):] if win > 1 else []
            recent_makers = [entry.maker for entry in recent]
            last_tone = selected[-1].tone_family if selected else None

            strict_eligible = [
                cand
                for cand in pool
                if remaining_quota.get(cand["maker"], 0) > 0
                and recent_makers.count(cand["maker"]) < max_per_win
                and cand["tone_family"] != last_tone
            ]
            if strict_eligible:
                chosen = strict_eligible[0]
                relaxed = False
            else:
                quota_eligible = [
                    cand
                    for cand in pool
                    if remaining_quota.get(cand["maker"], 0) > 0
                    and recent_makers.count(cand["maker"]) < max_per_win
                ]
                if quota_eligible:
                    chosen = quota_eligible[0]
                    relaxed = False
                else:
                    # Prefer candidates with remaining quota and minimum conflict in recent window
                    with_quota = [cand for cand in pool if remaining_quota.get(cand["maker"], 0) > 0]
                    fallback_pool = with_quota if with_quota else pool
                    chosen = min(
                        fallback_pool,
                        key=lambda cand: (
                            recent_makers.count(cand["maker"]),
                            1 if cand["tone_family"] == last_tone else 0,
                            -cand["score"],
                            cand["booth_id"],
                        ),
                    )
                    relaxed = True
                    relaxed_picks += 1

            pool.remove(chosen)
            if remaining_quota.get(chosen["maker"], 0) > 0:
                remaining_quota[chosen["maker"]] -= 1
            selected.append(
                DiversifiedBoothItem(
                    booth_id=chosen["booth_id"],
                    maker=chosen["maker"],
                    tone_family=chosen["tone_family"],
                    base_score=chosen["score"],
                    calibrated_prob=chosen["calibrated_prob"],
                    hours_since_tuning=chosen["hours_since_tuning"],
                    diversified_rank=len(selected) + 1,
                    window_relaxed=relaxed,
                )
            )

        consec_maker = sum(
            1 for idx in range(1, len(selected)) if selected[idx].maker == selected[idx - 1].maker
        )
        consec_tone = sum(
            1 for idx in range(1, len(selected)) if selected[idx].tone_family == selected[idx - 1].tone_family
        )
        distinct_makers = len({item.maker for item in selected})
        diag: list[str] = []
        if relaxed_picks > 0:
            diag.append("DIVERSITY_WINDOW_RELAXED")

        return DiversifiedSchedule(
            items=tuple(selected),
            quota_allocation=allocation,
            window_size=win,
            max_same_maker_per_window=max_per_win,
            consecutive_same_maker_count=consec_maker,
            consecutive_same_tone_count=consec_tone,
            window_relaxed_picks=relaxed_picks,
            distinct_makers=distinct_makers,
            diagnostic_codes=tuple(diag),
        )

    def _coerce_candidate(self, item: RankedBoothScore | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(item, RankedBoothScore):
            return {
                "booth_id": item.booth_id,
                "maker": item.maker,
                "tone_family": item.tone_family,
                "score": float(item.raw_logit),
                "calibrated_prob": float(item.calibrated_prob),
                "hours_since_tuning": float(item.hours_since_tuning),
            }
        maker = str(item["maker"]).lower()
        tone = str(item.get("tone_family") or MAKER_TONE_FAMILIES.get(maker, "warm_orchestral"))
        score = float(item.get("raw_logit", item.get("score", item.get("calibrated_prob", 0.0))))
        return {
            "booth_id": str(item["booth_id"]),
            "maker": maker,
            "tone_family": tone,
            "score": score,
            "calibrated_prob": float(item.get("calibrated_prob", 0.0)),
            "hours_since_tuning": float(item.get("hours_since_tuning", 24.0)),
        }
