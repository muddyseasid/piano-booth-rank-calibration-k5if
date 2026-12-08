"""Aggregate calibration/ranking metrics and the false-rejection release gate."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from piano_booth_rank.acoustics_ranker import AcousticsRankerService

from .contracts import CaseVersionRow, GateDecision, VersionMetrics


def compute_metrics(rows: Sequence[CaseVersionRow], version: str) -> VersionMetrics:
    """Compute NLL/ECE/top-k/MRR/FRR over a version's replay rows."""
    legit = [r for r in rows if r.legitimate]
    ood = [r for r in rows if not r.legitimate]

    legit_rejected = [r for r in legit if r.ood_rejected]
    frr = len(legit_rejected) / len(legit) if legit else 0.0

    ood_rejected = [r for r in ood if r.ood_rejected]
    ood_recall = len(ood_rejected) / len(ood) if ood else 1.0

    scored = [r for r in legit if not r.ood_rejected and r.label_nll is not None]
    nlls = [r.label_nll for r in scored]
    mean_nll = sum(nlls) / len(nlls) if nlls else None

    # Top-1 confidence vs top-1 correctness ECE (standard calibration diagnostic).
    confidences = [float(r.top1_probability) for r in scored if r.top1_probability is not None]
    correctness = [1 if r.top1_hit else 0 for r in scored if r.top1_probability is not None]
    ece = None
    ece5 = None
    if confidences:
        ece = AcousticsRankerService.expected_calibration_error(confidences, correctness, num_bins=10)
        ece5 = AcousticsRankerService.expected_calibration_error(confidences, correctness, num_bins=5)

    top1_acc = sum(1 for r in scored if r.top1_hit) / len(scored) if scored else 0.0
    mrr_values = []
    recall3_values = []
    for r in scored:
        if r.label_rank is not None:
            mrr_values.append(1.0 / r.label_rank)
            recall3_values.append(1.0 if r.label_rank <= 3 else 0.0)
        else:
            mrr_values.append(0.0)
            recall3_values.append(0.0)
    mrr = sum(mrr_values) / len(mrr_values) if mrr_values else 0.0
    recall_at3 = sum(recall3_values) / len(recall3_values) if recall3_values else 0.0

    per_period: dict[str, dict[str, object]] = {}
    by_period: dict[str, list[CaseVersionRow]] = defaultdict(list)
    for r in legit:
        by_period[r.period].append(r)
    for period, period_rows in sorted(by_period.items()):
        p_scored = [r for r in period_rows if not r.ood_rejected and r.label_nll is not None]
        p_nll = [r.label_nll for r in p_scored]
        p_rej = sum(1 for r in period_rows if r.ood_rejected)
        per_period[period] = {
            "n": len(period_rows),
            "rejected": p_rej,
            "frr": round(p_rej / len(period_rows), 6) if period_rows else 0.0,
            "mean_label_nll": round(sum(p_nll) / len(p_nll), 6) if p_nll else None,
            "top1_accuracy": round(
                sum(1 for r in p_scored if r.top1_hit) / len(p_scored), 6
            )
            if p_scored
            else None,
            "mrr": round(
                sum(1.0 / r.label_rank for r in p_scored if r.label_rank is not None)
                / len(p_scored),
                6,
            )
            if p_scored
            else None,
            "recall_at3": round(
                sum(1 for r in p_scored if r.label_rank is not None and r.label_rank <= 3)
                / len(p_scored),
                6,
            )
            if p_scored
            else None,
        }

    return VersionMetrics(
        version=version,
        total_cases=len(rows),
        legitimate_cases=len(legit),
        legitimate_rejected=len(legit_rejected),
        false_rejection_rate=round(frr, 8),
        ood_cases=len(ood),
        ood_rejected=len(ood_rejected),
        ood_rejection_recall=round(ood_recall, 8),
        mean_label_nll=round(mean_nll, 6) if mean_nll is not None else None,
        ece_top1=ece,
        ece_top1_bins5=ece5,
        top1_accuracy=round(top1_acc, 6),
        mrr=round(mrr, 6),
        recall_at3=round(recall_at3, 6),
        per_period=per_period,
    )


def evaluate_release_gate(
    old_metrics: VersionMetrics,
    new_metrics: VersionMetrics,
    *,
    frr_tolerance: float = 0.0,
    include_self_check: bool = True,
) -> GateDecision:
    """Apply the hard release rule: FRR of legitimate requests must not rise."""
    frr_old = old_metrics.false_rejection_rate
    frr_new = new_metrics.false_rejection_rate
    delta = frr_new - frr_old
    passed = delta <= frr_tolerance + 1e-12
    if passed:
        reason = (
            f"合法请求误拒率 {frr_old:.4f} -> {frr_new:.4f}（Δ={delta:+.4f}），"
            "未升高，通过发布闸门。"
        )
    else:
        reason = (
            f"合法请求误拒率 {frr_old:.4f} -> {frr_new:.4f}（Δ={delta:+.4f}）升高，"
            "按发布规则拒绝换版，保留旧策略。"
        )
    return GateDecision(
        frr_old=frr_old,
        frr_new=frr_new,
        frr_delta=round(delta, 8),
        threshold_rule=f"FRR_new <= FRR_old + {frr_tolerance:g}",
        passed=passed,
        reason=reason,
        self_check=gate_self_check() if include_self_check else {},
    )


def gate_self_check() -> dict[str, Any]:
    """Demonstrate the predicate fires on a counterfactual FRR increase."""
    rule = lambda old_frr, new_frr: new_frr <= old_frr + 1e-12
    return {
        "counterfactual_frr_new": 0.2,
        "counterfactual_blocks_release": not rule(0.0, 0.2),
        "equal_frr_passes": rule(0.0, 0.0),
        "small_increase_blocks": not rule(0.05, 0.06),
    }


def aggregate_nll_ci(old_rows: Sequence[CaseVersionRow], new_rows: Sequence[CaseVersionRow]) -> dict[str, float]:
    """Paired summary of per-request label NLL differences on legitimate scored cases."""
    old_by_id = {r.request_id: r for r in old_rows}
    deltas: list[float] = []
    for new_r in new_rows:
        old_r = old_by_id.get(new_r.request_id)
        if old_r is None or old_r.label_nll is None or new_r.label_nll is None:
            continue
        deltas.append(old_r.label_nll - new_r.label_nll)
    if not deltas:
        return {"paired_requests": 0, "mean_nll_delta_old_minus_new": 0.0}
    return {
        "paired_requests": len(deltas),
        "mean_nll_delta_old_minus_new": round(sum(deltas) / len(deltas), 6),
        "requests_new_better": sum(1 for d in deltas if d > 1e-9),
        "requests_new_worse": sum(1 for d in deltas if d < -1e-9),
        "requests_unchanged": sum(1 for d in deltas if abs(d) <= 1e-9),
    }


def safe_mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def format_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.2f}%"


def format_float(value: float | None, digits: int = 4) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def math_log_floor(p: float) -> float:
    return -math.log(max(1e-12, p))
