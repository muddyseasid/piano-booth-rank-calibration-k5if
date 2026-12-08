"""Contracts for single-pass Welford online voicing feature normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

DEFAULT_FEATURE_NAMES: Tuple[str, ...] = (
    "key_downweight_g",
    "pitch_center_mhz",
    "rt60_sec",
    "isolation_stc",
    "pedal_precision",
)


@dataclass
class WelfordAccumulatorState:
    """Mutable single-pass Welford online statistics state."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float = float("inf")
    max_val: float = float("-inf")
    max_abs_val: float = 0.0


@dataclass(frozen=True)
class FeatureStats:
    """Immutable finalized summary statistics for one acoustic feature dimension."""

    feature_name: str
    count: int
    mean: float
    variance: float
    std_dev: float
    is_constant: bool
    min_val: float
    max_val: float
    max_abs_baseline: float


@dataclass(frozen=True)
class NormalizedBoothFeatures:
    """Standardized feature z-scores for a single piano booth candidate."""

    booth_id: str
    raw_features: Dict[str, float]
    z_scores: Dict[str, float]
    constant_dims: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VoicingNormReport:
    """Batch normalization output containing per-booth z-scores and diagnostics."""

    stats_by_feature: Dict[str, FeatureStats]
    normalized_booths: Tuple[NormalizedBoothFeatures, ...]
    constant_features: Tuple[str, ...]
    max_abs_baseline: float
    eps: float
    diagnostic_codes: Tuple[str, ...] = field(default_factory=tuple)
