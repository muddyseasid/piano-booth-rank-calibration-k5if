"""Contracts for piano maker quota conservation and tone-family diversification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

MAKER_TONE_FAMILIES: dict[str, str] = {
    "steinway": "warm_orchestral",
    "bosendorfer": "viennese_dark",
    "yamaha": "bright_articulate",
    "fazioli": "crystalline_dynamic",
}


@dataclass(frozen=True)
class MakerQuotaAllocation:
    """Conserved per-maker slot quotas computed via Hamilton largest remainder."""

    total_slots: int
    quotas: Dict[str, int]
    remainders: Dict[str, float]
    conserved: bool


@dataclass(frozen=True)
class DiversifiedBoothItem:
    """Booth item after sliding-window maker and tone-family diversification."""

    booth_id: str
    maker: str
    tone_family: str
    base_score: float
    calibrated_prob: float
    hours_since_tuning: float
    diversified_rank: int
    window_relaxed: bool = False


@dataclass(frozen=True)
class DiversifiedSchedule:
    """Full diversified slate along with quota conservation and diversity metrics."""

    items: Tuple[DiversifiedBoothItem, ...]
    quota_allocation: MakerQuotaAllocation
    window_size: int
    max_same_maker_per_window: int
    consecutive_same_maker_count: int
    consecutive_same_tone_count: int
    window_relaxed_picks: int
    distinct_makers: int
    diagnostic_codes: Tuple[str, ...] = field(default_factory=tuple)
