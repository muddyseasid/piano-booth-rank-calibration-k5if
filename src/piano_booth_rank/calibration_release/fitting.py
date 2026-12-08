"""Temperature fitting and data-driven era sharing decisions.

The grid NLL MLE here mirrors
:meth:`AcousticsRankerService.calibrate_temperature` exactly (T grid
``0.10 .. 6.00`` step ``0.02``) and reuses the same numerically stable
shifted-softmax, so offline fitting and the online scorer share one math
contract.
"""

from __future__ import annotations

import math
import random
import zlib
from typing import Mapping, Sequence

from piano_booth_rank.acoustics_ranker import AcousticsRankerService
from piano_booth_rank.pianist_ctx_prep.contracts import VALID_PERIODS

from .contracts import (
    MAX_STANDALONE_CI_WIDTH,
    MIN_INDEPENDENT_FIT_N,
    EraFitDiagnostic,
    GroupingDecision,
    PartitionCVScore,
)

TEMP_GRID_LO = 0.10
TEMP_GRID_HI = 6.00
TEMP_GRID_STEP = 0.02
BOOTSTRAP_GRID_STEP = 0.05
CV_GRID_STEP = 0.05
_EPS = 1e-12


def temperature_grid(step: float = TEMP_GRID_STEP, lo: float = TEMP_GRID_LO, hi: float = TEMP_GRID_HI) -> list[float]:
    values: list[float] = []
    t = lo
    while t <= hi + 1e-9:
        values.append(round(t, 6))
        t = round(t + step, 6)
    return values


def nll_sum(logits_batch: Sequence[Sequence[float]], target_indices: Sequence[int], temperature: float) -> float:
    """Sum of negative log-likelihood of the annotated target booth."""
    total = 0.0
    for logits, target_idx in zip(logits_batch, target_indices):
        probs = AcousticsRankerService.shifted_softmax(logits, temperature=temperature)
        p = max(_EPS, float(probs[target_idx]))
        total -= math.log(p)
    return total


def fit_temperature(
    logits_batch: Sequence[Sequence[float]],
    target_indices: Sequence[int],
    *,
    step: float = TEMP_GRID_STEP,
) -> tuple[float, float]:
    """Fit T minimizing total NLL; return ``(T_hat, nll_per_case)``."""
    if not logits_batch or len(logits_batch) != len(target_indices):
        return 1.0, 0.0
    best_t = 1.0
    best_nll_sum = float("inf")
    for cand_t in temperature_grid(step=step):
        nll = nll_sum(logits_batch, target_indices, cand_t)
        if nll < best_nll_sum:
            best_nll_sum = nll
            best_t = cand_t
    return round(best_t, 4), best_nll_sum / len(logits_batch)


def fit_temperature_matches_repo_entry(
    logits_batch: Sequence[Sequence[float]], target_indices: Sequence[int]
) -> bool:
    """Guard that :func:`fit_temperature` agrees with the shipped calibrator."""
    repo_t = AcousticsRankerService.calibrate_temperature(logits_batch, target_indices)
    our_t, _ = fit_temperature(logits_batch, target_indices)
    return abs(repo_t - our_t) < 1e-9


def bootstrap_temperature(
    logits_batch: Sequence[Sequence[float]],
    target_indices: Sequence[int],
    *,
    n_boot: int = 120,
    seed: int = 20261208,
    step: float = BOOTSTRAP_GRID_STEP,
) -> dict[str, float]:
    """Non-parametric bootstrap distribution of the era T estimate."""
    n = len(logits_batch)
    rng = random.Random(seed)
    estimates: list[float] = []
    if n == 0:
        return {"mean": 1.0, "se": 0.0, "ci_low": 1.0, "ci_high": 1.0, "width": 0.0}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boot_rows = [logits_batch[i] for i in idx]
        boot_targets = [target_indices[i] for i in idx]
        t_hat, _ = fit_temperature(boot_rows, boot_targets, step=step)
        estimates.append(t_hat)
    estimates.sort()
    mean = sum(estimates) / len(estimates)
    variance = sum((t - mean) ** 2 for t in estimates) / max(1, len(estimates) - 1)
    se = math.sqrt(variance)
    low = estimates[int(0.025 * len(estimates))]
    high = estimates[int(0.975 * len(estimates)) - 1]
    return {
        "mean": round(mean, 4),
        "se": round(se, 4),
        "ci_low": round(low, 4),
        "ci_high": round(high, 4),
        "width": round(high - low, 4),
    }


def compute_era_diagnostic(
    period: str,
    samples: Sequence[tuple[Sequence[float], int]],
    *,
    n_boot: int = 120,
    seed: int = 20261208,
    ece_bins: int = 10,
) -> EraFitDiagnostic:
    """Fit one era standalone and assess whether its sample size is adequate."""
    rows = [s[0] for s in samples]
    targets = [s[1] for s in samples]
    t_mle, nll_per = fit_temperature(rows, targets)
    # Deterministic per-era bootstrap seed (Python's str hash is salted per process).
    era_seed = seed + (zlib.crc32(period.encode("utf-8")) % 100000)
    boot = bootstrap_temperature(rows, targets, n_boot=n_boot, seed=era_seed)

    ece_fit: float | None = None
    if rows:
        probs_conf: list[float] = []
        correct: list[int] = []
        for logits, target in zip(rows, targets):
            probs = AcousticsRankerService.shifted_softmax(logits, temperature=t_mle)
            top = max(range(len(probs)), key=lambda j: probs[j])
            probs_conf.append(float(probs[top]))
            correct.append(1 if top == target else 0)
        ece_fit = AcousticsRankerService.expected_calibration_error(
            probs_conf, correct, num_bins=ece_bins
        )

    # Sample count is the primary standalone-fit gate (the brief's "冷门时期
    # 样本少"); bootstrap CI width is reported as a volatility warning rather
    # than a hard disqualifier because NLL-MLE CIs under hard labels are wide.
    reasons: list[str] = []
    adequate = len(samples) >= MIN_INDEPENDENT_FIT_N
    if adequate:
        reasons.append(f"n_fit={len(samples)} ≥ {MIN_INDEPENDENT_FIT_N}，样本量支持独立温度")
    else:
        reasons.append(f"n_fit={len(samples)} < {MIN_INDEPENDENT_FIT_N} 条独立拟合下限，须共用温度")
    if boot["width"] > MAX_STANDALONE_CI_WIDTH:
        reasons.append(
            f"bootstrap 95% CI 宽度 {boot['width']:.2f} > {MAX_STANDALONE_CI_WIDTH:.2f}，"
            "点估计波动大，共用组可进一步降方差"
        )
    else:
        reasons.append(f"bootstrap CI 宽度 {boot['width']:.2f} 处于可控范围")
    return EraFitDiagnostic(
        period=period,
        n_fit=len(samples),
        t_mle=t_mle,
        nll_per_case=nll_per,
        ece_fit=ece_fit,
        bootstrap_mean=boot["mean"],
        bootstrap_se=boot["se"],
        ci_low=boot["ci_low"],
        ci_high=boot["ci_high"],
        ci_width=boot["width"],
        independent_eligible=adequate,
        eligibility_reasons=reasons,
    )


def all_set_partitions(items: Sequence[str]) -> list[tuple[tuple[str, ...], ...]]:
    """Enumerate all set partitions (Bell number) with deterministic block order."""
    items = tuple(items)
    partitions: list[tuple[tuple[str, ...], ...]] = []

    def recurse(index: int, blocks: list[list[str]]) -> None:
        if index == len(items):
            partitions.append(tuple(tuple(block) for block in blocks))
            return
        item = items[index]
        for k in range(len(blocks)):
            blocks[k].append(item)
            recurse(index + 1, blocks)
            blocks[k].pop()
        blocks.append([item])
        recurse(index + 1, blocks)
        blocks.pop()

    recurse(0, [])
    return partitions


def _fold_assignments(n: int, n_folds: int, rng: random.Random) -> list[list[int]]:
    indices = list(range(n))
    rng.shuffle(indices)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for pos, idx in enumerate(indices):
        folds[pos % n_folds].append(idx)
    return folds


def score_partition_cv(
    partition: Sequence[Sequence[str]],
    era_samples: Mapping[str, Sequence[tuple[Sequence[float], int]]],
    *,
    n_folds: int = 3,
    repeats: int = 4,
    seed: int = 20261208,
    fit_step: float = CV_GRID_STEP,
) -> PartitionCVScore:
    """Repeated stratified cross-validated NLL for one sharing partition.

    Within each fold, every block's shared T is refit on the training rows of
    its member eras only; held-out rows of the same block are scored. No
    acceptance-split data is touched.
    """
    rng = random.Random(seed)
    repeat_means: list[float] = []
    # Final (full-fit) temperatures for reporting the scheme.
    group_temps: dict[str, float] = {}

    for repeat in range(repeats):
        per_era_folds: dict[str, list[list[int]]] = {
            era: _fold_assignments(len(samples), n_folds, random.Random(rng.randrange(1 << 30)))
            for era, samples in era_samples.items()
        }
        held_nlls: list[float] = []
        for fold in range(n_folds):
            for block in partition:
                train_rows: list[Sequence[float]] = []
                train_targets: list[int] = []
                val: list[tuple[Sequence[float], int]] = []
                for era in block:
                    samples = era_samples[era]
                    fold_idx = per_era_folds[era][fold]
                    fold_set = set(fold_idx)
                    for i, sample in enumerate(samples):
                        if i in fold_set:
                            val.append(sample)
                        else:
                            train_rows.append(sample[0])
                            train_targets.append(sample[1])
                if not val:
                    continue
                t_block, _ = fit_temperature(train_rows, train_targets, step=fit_step)
                for logits, target in val:
                    probs = AcousticsRankerService.shifted_softmax(logits, temperature=t_block)
                    held_nlls.append(-math.log(max(_EPS, float(probs[target]))))
        if held_nlls:
            repeat_means.append(sum(held_nlls) / len(held_nlls))

    cv_mean = sum(repeat_means) / len(repeat_means)
    if len(repeat_means) > 1:
        sd = math.sqrt(sum((m - cv_mean) ** 2 for m in repeat_means) / (len(repeat_means) - 1))
        cv_se = sd / math.sqrt(len(repeat_means))
    else:
        cv_se = 0.0

    for block in partition:
        rows = [s[0] for era in block for s in era_samples[era]]
        targets = [s[1] for era in block for s in era_samples[era]]
        t_full, _ = fit_temperature(rows, targets, step=TEMP_GRID_STEP)
        for era in block:
            group_temps[era] = t_full

    return PartitionCVScore(
        partition=tuple(tuple(block) for block in partition),
        group_temperatures=group_temps,
        cv_nll_mean=cv_mean,
        cv_nll_se=cv_se,
        n_groups=len(partition),
    )


def select_grouping(
    era_samples: Mapping[str, Sequence[tuple[Sequence[float], int]]],
    *,
    n_boot: int = 120,
    cv_folds: int = 3,
    cv_repeats: int = 4,
    seed: int = 20261208,
    candidate_limit: int = 12,
) -> GroupingDecision:
    """Fit per-era diagnostics and choose the era sharing partition.

    Decision rule (fit data only, auditable):

    * Every era gets a standalone NLL-MLE temperature plus a bootstrap CI that
      quantifies small-sample volatility.
    * An era is ``sample_adequate`` when its fit count reaches
      :data:`MIN_INDEPENDENT_FIT_N`; such eras may keep their own temperature
      (the CI width is reported as stability evidence).
    * Cold eras (fewer fit requests) are forbidden from forming a singleton
      group: they must share a temperature with each other or with an
      adequate era. This directly prevents the amplified variance of a
      standalone cold-era fit.
    * All 52 era partitions are scored by repeated stratified 3-fold CV NLL.
      Among the feasible partitions we take the best CV score and apply the
      one-standard-error parsimony rule, choosing the coarsest partition
      (fewest temperature groups) within ``best + 1 SE``; deterministic
      partition keys break ties.
    """
    # Canonical period order (VALID_PERIODS is a frozenset whose iteration order
    # is hash-randomized across processes); partition enumeration must be stable.
    periods = sorted(p for p in VALID_PERIODS if p in era_samples)
    diagnostics = {
        period: compute_era_diagnostic(
            period, era_samples[period], n_boot=n_boot, seed=seed
        )
        for period in periods
    }
    adequate_periods = {
        p for p, d in diagnostics.items() if d.n_fit >= MIN_INDEPENDENT_FIT_N
    }
    cold_periods = [p for p in periods if p not in adequate_periods]

    scores = [
        score_partition_cv(
            partition,
            era_samples,
            n_folds=cv_folds,
            repeats=cv_repeats,
            seed=seed + 17,
        )
        for partition in all_set_partitions(periods)
    ]

    def is_feasible(partition: Sequence[Sequence[str]]) -> bool:
        for block in partition:
            if len(block) == 1 and block[0] in cold_periods:
                return False
        return True

    feasible_scores = [s for s in scores if is_feasible(s.partition)]
    feasible_scores.sort(
        key=lambda s: (s.cv_nll_mean, s.n_groups, _partition_sort_key(s.partition))
    )
    best_feasible = feasible_scores[0]
    tolerance = best_feasible.cv_nll_mean + max(best_feasible.cv_nll_se, 1e-6)
    within_one_se = [
        s for s in feasible_scores if s.cv_nll_mean <= tolerance + 1e-12
    ]
    selected = min(
        within_one_se,
        key=lambda s: (s.n_groups, _partition_sort_key(s.partition), s.cv_nll_mean),
    )

    best_all = min(scores, key=lambda s: s.cv_nll_mean)
    rationale: list[str] = []
    for period in periods:
        d = diagnostics[period]
        if period in adequate_periods:
            rationale.append(
                f"{period}: {d.n_fit} 条拟合样本（≥{MIN_INDEPENDENT_FIT_N}），独立 T_hat={d.t_mle:.2f}，"
                f"bootstrap CI[{d.ci_low:.2f},{d.ci_high:.2f}] 宽度 {d.ci_width:.2f}，"
                "样本量支持纠正该组自身的置信偏差。"
            )
        else:
            rationale.append(
                f"{period}: 仅 {d.n_fit} 条拟合样本（<{MIN_INDEPENDENT_FIT_N}），独立 T_hat={d.t_mle:.2f} 但 "
                f"bootstrap CI[{d.ci_low:.2f},{d.ci_high:.2f}] 宽度 {d.ci_width:.2f}，"
                "单独拟合波动被放大，按规则必须并入共用温度组。"
            )
    rationale.append(
        f"枚举全部 {len(scores)} 种时期分区并做重复 {cv_repeats} 次 {cv_folds} 折交叉验证；"
        f"全局最优 CV NLL={best_all.cv_nll_mean:.4f}（{_partition_label(best_all.partition)}）。"
    )
    rationale.append(
        f"在“冷门时期不得单独成组”的 {len(feasible_scores)} 个可行方案中，最优 CV NLL="
        f"{best_feasible.cv_nll_mean:.4f}（{_partition_label(best_feasible.partition)}）；"
        f"按一倍标准误简约规则选定 {selected.n_groups} 个温度组："
        f"{_partition_label(selected.partition)}，CV NLL={selected.cv_nll_mean:.4f}。"
    )

    top_candidates = feasible_scores[:candidate_limit]
    temperature_map = dict(selected.group_temperatures)
    return GroupingDecision(
        era_diagnostics=diagnostics,
        cv_candidates=top_candidates,
        selected=selected,
        temperature_by_period=temperature_map,
        rule_summary=(
            f"sample gate n_fit>={MIN_INDEPENDENT_FIT_N} for standalone eras; cold eras must share; "
            "all partitions scored by repeated 3-fold CV NLL; one-SE parsimony over feasible partitions"
        ),
        rationale=rationale,
    )


def _partition_sort_key(partition: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(sorted(block)) for block in sorted(partition, key=lambda b: sorted(b)))


def _partition_label(partition: Sequence[Sequence[str]]) -> str:
    return " | ".join("+".join(block) for block in partition)


def scheme_temperature_map(
    scheme: str,
    era_t: Mapping[str, float],
    global_t: float,
    selected_map: Mapping[str, float],
) -> dict[str, float]:
    """Build a temperature map for contrast schemes used in the report."""
    if scheme == "global":
        return {p: global_t for p in era_t}
    if scheme == "per_era":
        return dict(era_t)
    if scheme == "grouped":
        return dict(selected_map)
    raise ValueError(f"Unknown scheme {scheme!r}")


def paired_bootstrap_delta(
    old_nlls: Sequence[float],
    new_nlls: Sequence[float],
    *,
    n_boot: int = 500,
    seed: int = 424242,
) -> dict[str, float]:
    """Paired bootstrap CI for mean NLL improvement (old - new > 0 means better)."""
    n = min(len(old_nlls), len(new_nlls))
    rng = random.Random(seed)
    deltas = [old_nlls[i] - new_nlls[i] for i in range(n)]
    boots: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(deltas[i] for i in idx) / n)
    boots.sort()
    return {
        "mean_delta": round(sum(deltas) / n, 6),
        "ci95_low": round(boots[int(0.025 * n_boot)], 6),
        "ci95_high": round(boots[int(0.975 * n_boot) - 1], 6),
        "better_fraction": round(sum(1 for d in deltas if d > 0) / n, 4),
    }
