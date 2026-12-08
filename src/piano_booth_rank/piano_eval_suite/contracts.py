"""Contracts for offline NDCG@k, MRR, and maker/tone-family diversity evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class EvalCaseInput:
    """Single offline evaluation query with relevant booth ground truth and predictions."""

    query_id: str
    relevant_booths: Tuple[str, ...]
    predicted_booth_ids: Tuple[str, ...]
    predicted_makers: Tuple[str, ...]
    predicted_tone_families: Tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalCaseResult:
    """Per-query evaluation metrics and explicit edge-bucket classification."""

    query_id: str
    bucket: str
    ndcg_at_k: float | None
    mrr: float | None
    recall_at_k: float | None
    maker_entropy: float
    distinct_makers: int
    distinct_tone_families: int


@dataclass(frozen=True)
class EvalBucketCounts:
    """Explicit diagnostic counts for empty-relevant, empty-prediction, and all-negative queries."""

    total_cases: int
    evaluated_cases: int
    empty_relevant_set: int
    empty_predictions: int
    all_negative_bucket: int


@dataclass(frozen=True)
class EvalSuiteSummary:
    """Aggregate offline evaluation report across all queries."""

    k: int
    mean_ndcg_at_k: float
    mean_mrr: float
    mean_recall_at_k: float
    mean_maker_entropy: float
    mean_distinct_makers: float
    bucket_counts: EvalBucketCounts
    case_results: Tuple[EvalCaseResult, ...]
    diagnostic_codes: Tuple[str, ...] = field(default_factory=tuple)
