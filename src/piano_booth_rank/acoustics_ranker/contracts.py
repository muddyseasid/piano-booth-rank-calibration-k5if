"""Contracts for temperature-scaled acoustics ranking and free-energy OOD gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class AcousticsScoringWeights:
    """Linear acoustic affinity weights used to compute raw booth logits."""

    period_match_bonus: float = 2.1
    preferred_maker_bonus: float = 1.6
    rt60_distance_penalty: float = 2.4
    isolation_margin_weight: float = 0.25
    isolation_deficit_penalty: float = 3.2
    pedal_alignment_weight: float = 1.4
    z_stability_weight: float = 0.35


@dataclass(frozen=True)
class RankedBoothScore:
    """Scored and calibrated piano booth ranking candidate."""

    booth_id: str
    maker: str
    tone_family: str
    raw_logit: float
    calibrated_prob: float
    hours_since_tuning: float
    rank: int
    reason_tags: Tuple[str, ...] = ()


@dataclass(frozen=True)
class CalibrationCacheEntry:
    """Cached scoring profile bound to a specific conservatory policy config_hash."""

    config_hash: str
    policy_version: int
    temperature: float
    free_energy_threshold: float
    min_domain_coverage: float
    hits: int = 0


@dataclass(frozen=True)
class AcousticsRankResult:
    """Output of acoustics ranking including shifted LSE, free energy, and OOD status."""

    request_id: str
    config_hash: str
    temperature: float
    log_sum_exp: float
    free_energy: float
    ood_rejected: bool
    rejection_reason: str | None
    ranked_booths: Tuple[RankedBoothScore, ...]
    cache_hit: bool = False
    diagnostic_codes: Tuple[str, ...] = field(default_factory=tuple)
