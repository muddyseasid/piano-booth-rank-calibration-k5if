"""Offline evaluation suite for NDCG@k, MRR, and maker/tone diversity metrics."""

from .contracts import (
    EvalBucketCounts,
    EvalCaseInput,
    EvalCaseResult,
    EvalSuiteSummary,
)
from .service import PianoEvalSuiteService

__all__ = [
    "EvalBucketCounts",
    "EvalCaseInput",
    "EvalCaseResult",
    "EvalSuiteSummary",
    "PianoEvalSuiteService",
]
