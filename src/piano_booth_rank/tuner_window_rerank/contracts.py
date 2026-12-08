"""Contracts for half-open tuner maintenance windows and batch-invariant reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class MaintenanceWindow:
    """Half-open tuner voicing/tuning maintenance window [start_min, end_min)."""

    window_id: str
    booth_id: str
    start_min: int
    end_min: int
    technician: str = "staff_tuner"
    task: str = "voicing"


@dataclass(frozen=True)
class RerankCandidateInput:
    """Single candidate booth passed into tuner window filtering and decay rerank."""

    booth_id: str
    maker: str
    tone_family: str
    base_score: float
    hours_since_tuning: float
    valid_mask: bool = True


@dataclass(frozen=True)
class ExcludedBoothRecord:
    """Record of a booth excluded by a half-open maintenance window."""

    booth_id: str
    window_id: str
    window_range: Tuple[int, int]
    reason_code: str = "TUNER_MAINTENANCE_EXCLUDED"


@dataclass(frozen=True)
class RerankedBoothOutput:
    """Reranked booth score after half-open window filtering and stability decay."""

    booth_id: str
    maker: str
    tone_family: str
    base_score: float
    tuning_stability_factor: float
    final_score: float
    hours_since_tuning: float
    rerank_position: int


@dataclass(frozen=True)
class TunerRerankResult:
    """Reranking output for a single booking request."""

    request_id: str
    config_hash: str
    slot_start_min: int
    slot_end_min: int
    half_life_hours: float
    kept_booths: Tuple[RerankedBoothOutput, ...]
    excluded_booths: Tuple[ExcludedBoothRecord, ...]
    diagnostic_codes: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BatchedRerankRequest:
    """Padded request entry inside a mixed-length batch reranking call."""

    request_id: str
    slot_start_min: int
    slot_end_min: int
    candidates: Tuple[RerankCandidateInput, ...]
