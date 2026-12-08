"""Contracts for annotated calibration corpus and version-switch evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

FIT_SPLIT = "fit"
ACCEPT_SPLIT = "accept"
VALID_SPLITS = (FIT_SPLIT, ACCEPT_SPLIT)

#: Minimum number of fit requests an era needs to justify its own temperature.
MIN_INDEPENDENT_FIT_N = 24
#: Bootstrap 95% CI half-width (in T units) above which a standalone fit is unstable.
MAX_STANDALONE_CI_WIDTH = 0.70


@dataclass(frozen=True)
class AnnotatedCase:
    """One annotated request in the calibration/acceptance corpus."""

    request_id: str
    split: str
    legitimate: bool
    period: str
    request: Mapping[str, Any]
    label_booth_id: str | None = None
    annotation: Mapping[str, Any] = field(default_factory=dict)

    @property
    def label_index(self) -> int | None:
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "split": self.split,
            "legitimate": self.legitimate,
            "period": self.period,
            "label_booth_id": self.label_booth_id,
            "annotation": dict(self.annotation),
            "request": dict(self.request),
        }


@dataclass
class EraFitDiagnostic:
    """Per-era standalone temperature fit and small-sample stability evidence."""

    period: str
    n_fit: int
    t_mle: float
    nll_per_case: float
    ece_fit: float | None
    bootstrap_mean: float
    bootstrap_se: float
    ci_low: float
    ci_high: float
    ci_width: float
    independent_eligible: bool
    eligibility_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "n_fit": self.n_fit,
            "t_mle": self.t_mle,
            "nll_per_case": round(self.nll_per_case, 6),
            "ece_fit": None if self.ece_fit is None else round(self.ece_fit, 6),
            "bootstrap_mean": round(self.bootstrap_mean, 4),
            "bootstrap_se": round(self.bootstrap_se, 4),
            "ci95_low": round(self.ci_low, 4),
            "ci95_high": round(self.ci_high, 4),
            "ci95_width": round(self.ci_width, 4),
            "independent_eligible": self.independent_eligible,
            "eligibility_reasons": list(self.eligibility_reasons),
        }


@dataclass
class PartitionCVScore:
    """Cross-validated fit error for one era-partition (sharing scheme)."""

    partition: tuple[tuple[str, ...], ...]
    group_temperatures: Mapping[str, float]
    cv_nll_mean: float
    cv_nll_se: float
    n_groups: int

    def partition_key(self) -> list[list[str]]:
        return [list(block) for block in self.partition]

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition": [list(block) for block in self.partition],
            "groups": [
                {"periods": list(block), "temperature": self.group_temperatures[block[0]]}
                for block in self.partition
            ],
            "temperature_by_period": dict(self.group_temperatures),
            "cv_nll_mean": round(self.cv_nll_mean, 6),
            "cv_nll_se": round(self.cv_nll_se, 6),
            "n_temperature_groups": self.n_groups,
        }


@dataclass
class GroupingDecision:
    """Data-driven era sharing decision made from fit data only."""

    era_diagnostics: dict[str, EraFitDiagnostic]
    cv_candidates: list[PartitionCVScore]
    selected: PartitionCVScore
    temperature_by_period: dict[str, float]
    rule_summary: str
    rationale: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule_summary,
            "rationale": list(self.rationale),
            "era_diagnostics": {p: d.to_dict() for p, d in self.era_diagnostics.items()},
            "cv_candidates": [c.to_dict() for c in self.cv_candidates],
            "selected_partition": self.selected.to_dict(),
            "temperature_by_period": dict(self.temperature_by_period),
        }


@dataclass
class CaseVersionRow:
    """Item-by-item old-vs-new result for a single annotated request."""

    request_id: str
    period: str
    split: str
    legitimate: bool
    label_booth_id: str | None
    version: str
    policy_version: int | None
    config_hash: str | None
    temperature_used: float | None
    ood_rejected: bool
    rejection_reason: str | None
    free_energy: float | None
    ranked_booth_ids: list[str]
    top1_booth_id: str | None
    top1_probability: float | None
    label_rank: int | None
    label_probability: float | None
    label_nll: float | None
    top1_hit: bool
    label_in_top3: bool
    label_in_final: bool | None
    final_booth_ids: list[str]
    http_match: bool | None = None
    http_max_prob_diff: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "period": self.period,
            "split": self.split,
            "legitimate": self.legitimate,
            "label_booth_id": self.label_booth_id,
            "version": self.version,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "temperature_used": self.temperature_used,
            "ood_rejected": self.ood_rejected,
            "rejection_reason": self.rejection_reason,
            "free_energy": None if self.free_energy is None else round(self.free_energy, 6),
            "ranked_booth_ids": self.ranked_booth_ids,
            "top1_booth_id": self.top1_booth_id,
            "top1_probability": None
            if self.top1_probability is None
            else round(self.top1_probability, 8),
            "label_rank": self.label_rank,
            "label_probability": None
            if self.label_probability is None
            else round(self.label_probability, 8),
            "label_nll": None if self.label_nll is None else round(self.label_nll, 6),
            "top1_hit": self.top1_hit,
            "label_in_top3": self.label_in_top3,
            "label_in_final": self.label_in_final,
            "final_booth_ids": self.final_booth_ids,
            "http_match": self.http_match,
            "http_max_prob_diff": self.http_max_prob_diff,
        }


@dataclass
class VersionMetrics:
    """Aggregate acceptance metrics for one policy version."""

    version: str
    total_cases: int
    legitimate_cases: int
    legitimate_rejected: int
    false_rejection_rate: float
    ood_cases: int
    ood_rejected: int
    ood_rejection_recall: float
    mean_label_nll: float | None
    ece_top1: float | None
    top1_accuracy: float
    mrr: float
    recall_at3: float
    ece_top1_bins5: float | None = None
    per_period: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class GateDecision:
    """Release gate result for the legitimate-request false-rejection rate."""

    frr_old: float
    frr_new: float
    frr_delta: float
    threshold_rule: str
    passed: bool
    reason: str
    self_check: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)
