"""Single-pass Welford online normalizer preventing cancellation and zero division."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Any, Mapping, Sequence

from .contracts import (
    DEFAULT_FEATURE_NAMES,
    FeatureStats,
    NormalizedBoothFeatures,
    VoicingNormReport,
    WelfordAccumulatorState,
)


class VoicingWelfordNormalizer:
    """Standardizes voicing, pitch-center, and acoustic features via Welford reduction."""

    def __init__(
        self,
        feature_names: Sequence[str] = DEFAULT_FEATURE_NAMES,
        eps: float = 1e-8,
        ddof: int = 1,
        zero_var_tol: float = 1e-12,
    ) -> None:
        if eps <= 0.0:
            raise ValueError("eps must be strictly positive")
        if ddof not in (0, 1):
            raise ValueError("ddof must be 0 (population) or 1 (sample)")
        self.feature_names = tuple(feature_names)
        self.eps = float(eps)
        self.ddof = int(ddof)
        self.zero_var_tol = float(zero_var_tol)

    @staticmethod
    def update_state(state: WelfordAccumulatorState, value: float) -> None:
        """Update running mean and centered sum of squares M2 in a single pass."""
        if not math.isfinite(value):
            raise ValueError(f"Non-finite feature value encountered: {value}")
        state.count += 1
        delta = value - state.mean
        state.mean += delta / state.count
        delta2 = value - state.mean
        state.m2 = max(0.0, state.m2 + delta * delta2)
        if value < state.min_val:
            state.min_val = value
        if value > state.max_val:
            state.max_val = value
        abs_v = abs(value)
        if abs_v > state.max_abs_val:
            state.max_abs_val = abs_v

    @staticmethod
    def merge_states(left: WelfordAccumulatorState, right: WelfordAccumulatorState) -> WelfordAccumulatorState:
        """Combine two disjoint Welford accumulators using Chan's parallel formula."""
        if left.count == 0:
            return WelfordAccumulatorState(
                count=right.count,
                mean=right.mean,
                m2=right.m2,
                min_val=right.min_val,
                max_val=right.max_val,
                max_abs_val=right.max_abs_val,
            )
        if right.count == 0:
            return WelfordAccumulatorState(
                count=left.count,
                mean=left.mean,
                m2=left.m2,
                min_val=left.min_val,
                max_val=left.max_val,
                max_abs_val=left.max_abs_val,
            )
        total = left.count + right.count
        delta = right.mean - left.mean
        merged_mean = left.mean + delta * (right.count / total)
        merged_m2 = max(
            0.0,
            left.m2 + right.m2 + (delta * delta) * (left.count * right.count / total),
        )
        return WelfordAccumulatorState(
            count=total,
            mean=merged_mean,
            m2=merged_m2,
            min_val=min(left.min_val, right.min_val),
            max_val=max(left.max_val, right.max_val),
            max_abs_val=max(left.max_abs_val, right.max_abs_val),
        )

    def finalize_state(self, feature_name: str, state: WelfordAccumulatorState) -> FeatureStats:
        """Finalize variance and safe std_dev with eps inside the square root."""
        if state.count == 0:
            return FeatureStats(
                feature_name=feature_name,
                count=0,
                mean=0.0,
                variance=0.0,
                std_dev=math.sqrt(self.eps),
                is_constant=True,
                min_val=0.0,
                max_val=0.0,
                max_abs_baseline=0.0,
            )
        denom = state.count if self.ddof == 0 else max(1, state.count - 1)
        variance = max(0.0, state.m2 / denom) if state.count > 1 else 0.0
        is_constant = state.count <= 1 or variance <= self.zero_var_tol or (state.max_val == state.min_val)
        std_dev = math.sqrt(variance + self.eps)
        return FeatureStats(
            feature_name=feature_name,
            count=state.count,
            mean=state.mean,
            variance=variance,
            std_dev=std_dev,
            is_constant=is_constant,
            min_val=state.min_val,
            max_val=state.max_val,
            max_abs_baseline=state.max_abs_val,
        )

    def fit_transform(self, booths: Sequence[Any]) -> VoicingNormReport:
        """Fit Welford statistics across booth candidates and return standardized z-scores."""
        states = {name: WelfordAccumulatorState() for name in self.feature_names}
        extracted_rows: list[tuple[str, dict[str, float]]] = []

        for booth in booths:
            booth_id, feat_map = self._extract_features(booth)
            extracted_rows.append((booth_id, feat_map))
            for name in self.feature_names:
                self.update_state(states[name], feat_map[name])

        stats_by_feature = {
            name: self.finalize_state(name, states[name])
            for name in self.feature_names
        }
        constant_features = tuple(
            name for name in self.feature_names if stats_by_feature[name].is_constant
        )
        max_abs_baseline = max(
            (st.max_abs_baseline for st in stats_by_feature.values()),
            default=0.0,
        )

        normalized_rows: list[NormalizedBoothFeatures] = []
        for booth_id, feat_map in extracted_rows:
            z_scores: dict[str, float] = {}
            for name in self.feature_names:
                st = stats_by_feature[name]
                if st.is_constant:
                    z_scores[name] = 0.0
                else:
                    z_scores[name] = (feat_map[name] - st.mean) / st.std_dev
            normalized_rows.append(
                NormalizedBoothFeatures(
                    booth_id=booth_id,
                    raw_features=feat_map,
                    z_scores=z_scores,
                    constant_dims=constant_features,
                )
            )

        codes = ["CONSTANT_FEATURE_ZERO_VAR"] if constant_features else []
        return VoicingNormReport(
            stats_by_feature=stats_by_feature,
            normalized_booths=tuple(normalized_rows),
            constant_features=constant_features,
            max_abs_baseline=max_abs_baseline,
            eps=self.eps,
            diagnostic_codes=tuple(codes),
        )

    def normalize_decimal_reference(self, values: Sequence[float]) -> tuple[float, float, list[float]]:
        """Compute high-precision 60-digit Decimal reference mean, variance, and z-scores."""
        if not values:
            return 0.0, 0.0, []
        getcontext().prec = 60
        dec_vals = [Decimal(repr(float(v))) for v in values]
        n = Decimal(len(dec_vals))
        mean_d = sum(dec_vals) / n
        denom = n if self.ddof == 0 else Decimal(max(1, len(dec_vals) - 1))
        if len(dec_vals) <= 1:
            var_d = Decimal("0")
        else:
            var_d = sum((v - mean_d) * (v - mean_d) for v in dec_vals) / denom
        if var_d <= Decimal(repr(self.zero_var_tol)):
            return float(mean_d), 0.0, [0.0 for _ in dec_vals]
        std_d = (var_d + Decimal(repr(self.eps))).sqrt()
        zs = [float((v - mean_d) / std_d) for v in dec_vals]
        return float(mean_d), float(var_d), zs

    def _extract_features(self, item: Any) -> tuple[str, dict[str, float]]:
        if isinstance(item, Mapping):
            booth_id = str(item.get("booth_id", ""))
            feats = {name: float(item.get(name, 0.0)) for name in self.feature_names}
            return booth_id, feats
        booth_id = str(getattr(item, "booth_id"))
        feats = {name: float(getattr(item, name)) for name in self.feature_names}
        return booth_id, feats
