"""Acoustics ranker with shifted LogSumExp, temperature calibration, and OOD gating."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Dict, Mapping, Sequence, Tuple

from piano_booth_rank.pianist_ctx_prep.contracts import (
    VALID_PERIODS,
    BoothCandidate,
    PianistContext,
)
from piano_booth_rank.voicing_welford_norm.contracts import VoicingNormReport

from .contracts import (
    AcousticsRankResult,
    AcousticsScoringWeights,
    CalibrationCacheEntry,
    RankedBoothScore,
)


class AcousticsRankerService:
    """Ranks candidate piano booths with numerically stable LogSumExp and OOD gating."""

    def __init__(
        self,
        weights: AcousticsScoringWeights | None = None,
        config_hash: str = "bootstrap",
        policy_version: int = 1,
        temperature: float = 1.15,
        ood_free_energy_threshold: float = -1.2,
        min_domain_coverage: float = 0.35,
        temperature_by_period: Mapping[str, float] | None = None,
    ) -> None:
        self.weights = weights or AcousticsScoringWeights()
        self._config_hash = config_hash
        self._policy_version = policy_version
        self._temperature = max(0.05, float(temperature))
        self._temperature_by_period = self._normalize_period_temperatures(temperature_by_period)
        self._free_energy_threshold = float(ood_free_energy_threshold)
        self._min_domain_coverage = float(min_domain_coverage)
        self._cache: Dict[str, AcousticsRankResult] = {}
        self._cache_meta = CalibrationCacheEntry(
            config_hash=self._config_hash,
            policy_version=self._policy_version,
            temperature=self._temperature,
            free_energy_threshold=self._free_energy_threshold,
            min_domain_coverage=self._min_domain_coverage,
            hits=0,
        )
        self.invalidation_count = 0

    @staticmethod
    def _normalize_period_temperatures(
        raw: Mapping[str, float] | None,
    ) -> Dict[str, float]:
        """Normalize era-grouped temperature map; unknown periods are dropped."""
        if not raw:
            return {}
        normalized: Dict[str, float] = {}
        for key, value in raw.items():
            period = str(key).strip().lower()
            if period not in VALID_PERIODS:
                continue
            temp = max(0.05, float(value))
            if math.isfinite(temp):
                normalized[period] = round(temp, 4)
        return normalized

    def resolve_temperature(
        self,
        repertoire_period: str | None,
        temperature_override: float | None = None,
    ) -> float:
        """Resolve the scoring temperature for a request era.

        Explicit per-call override wins (offline fitting/replay); otherwise the
        policy's era-grouped map is used, falling back to the global scalar.
        """
        if temperature_override is not None:
            return max(0.05, float(temperature_override))
        period = str(repertoire_period or "").strip().lower()
        if period in self._temperature_by_period:
            return self._temperature_by_period[period]
        return self._temperature

    @property
    def temperature_by_period(self) -> Mapping[str, float]:
        return dict(self._temperature_by_period)


    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def invalidate_cache(
        self,
        *,
        new_config_hash: str,
        policy_version: int,
        policy_payload: Mapping[str, object] | None = None,
    ) -> None:
        """Clear config-bound scoring cache when conservatory_vault updates policy."""
        self._cache.clear()
        self._config_hash = new_config_hash
        self._policy_version = policy_version
        if policy_payload:
            if "temperature" in policy_payload:
                self._temperature = max(0.05, float(policy_payload["temperature"]))
            # Absent key (e.g. rollback to a global-temperature version) resets the era map.
            self._temperature_by_period = self._normalize_period_temperatures(
                policy_payload.get("temperature_by_period")
            )
            if "ood_free_energy_threshold" in policy_payload:
                self._free_energy_threshold = float(policy_payload["ood_free_energy_threshold"])
            if "min_domain_coverage" in policy_payload:
                self._min_domain_coverage = float(policy_payload["min_domain_coverage"])
        self._cache_meta = CalibrationCacheEntry(
            config_hash=self._config_hash,
            policy_version=self._policy_version,
            temperature=self._temperature,
            free_energy_threshold=self._free_energy_threshold,
            min_domain_coverage=self._min_domain_coverage,
            hits=0,
        )
        self.invalidation_count += 1

    @staticmethod
    def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
        """Compute local-max-shifted LogSumExp(logits / T) without overflow or underflow."""
        if not logits:
            return float("-inf")
        temp = max(1e-6, float(temperature))
        scaled = [float(x) / temp for x in logits]
        max_u = max(scaled)
        if not math.isfinite(max_u):
            raise ValueError("Logits contain non-finite values")
        exp_sum = sum(math.exp(u - max_u) for u in scaled)
        return max_u + math.log(exp_sum)

    @classmethod
    def shifted_softmax(cls, logits: Sequence[float], temperature: float = 1.0) -> Tuple[float, ...]:
        """Compute numerically stable temperature-scaled Softmax probabilities."""
        if not logits:
            return ()
        temp = max(1e-6, float(temperature))
        lse = cls.shifted_logsumexp(logits, temp)
        probs = [math.exp((float(x) / temp) - lse) for x in logits]
        total = sum(probs)
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(logits)
            return tuple(uniform for _ in logits)
        return tuple(p / total for p in probs)

    @classmethod
    def decimal_softmax_and_lse(
        cls,
        logits: Sequence[float],
        temperature: float = 1.0,
    ) -> Tuple[float, Tuple[float, ...]]:
        """High-precision 60-digit Decimal reference for LogSumExp and Softmax verification."""
        if not logits:
            return float("-inf"), ()
        getcontext().prec = 60
        temp_d = Decimal(repr(max(1e-6, float(temperature))))
        scaled = [Decimal(repr(float(x))) / temp_d for x in logits]
        max_u = max(scaled)
        exp_terms = [(u - max_u).exp() for u in scaled]
        sum_exp = sum(exp_terms)
        lse_d = max_u + sum_exp.ln()
        probs_d = [term / sum_exp for term in exp_terms]
        return float(lse_d), tuple(float(p) for p in probs_d)

    @staticmethod
    def expected_calibration_error(
        probabilities: Sequence[float],
        labels: Sequence[int],
        num_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error (ECE) over probability-label pairs."""
        if not probabilities or len(probabilities) != len(labels):
            return 0.0
        n = len(probabilities)
        ece = 0.0
        for b in range(num_bins):
            low = b / num_bins
            high = (b + 1) / num_bins
            bucket = [
                (p, y)
                for p, y in zip(probabilities, labels)
                if (low <= p < high) or (b == num_bins - 1 and p == 1.0)
            ]
            if not bucket:
                continue
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(1.0 if y > 0 else 0.0 for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
        return round(ece, 8)

    @classmethod
    def calibrate_temperature(
        cls,
        logits_batch: Sequence[Sequence[float]],
        target_indices: Sequence[int],
    ) -> float:
        """Fit scalar temperature T minimizing negative log-likelihood on validation samples."""
        if not logits_batch or len(logits_batch) != len(target_indices):
            return 1.0
        best_temp = 1.0
        best_nll = float("inf")
        for step in range(5, 301):
            cand_t = step * 0.02
            nll = 0.0
            for logits, target_idx in zip(logits_batch, target_indices):
                probs = cls.shifted_softmax(logits, temperature=cand_t)
                p = max(1e-12, probs[target_idx])
                nll -= math.log(p)
            if nll < best_nll:
                best_nll = nll
                best_temp = cand_t
        return round(best_temp, 4)

    def compute_free_energy(self, logits: Sequence[float], temperature: float | None = None) -> float:
        """Compute Helmholtz free energy E = -T * LSE(logits / T)."""
        if not logits:
            return float("inf")
        temp = self._temperature if temperature is None else max(1e-6, float(temperature))
        return -temp * self.shifted_logsumexp(logits, temp)

    def score_booths(
        self,
        context: PianistContext,
        booths: Sequence[BoothCandidate],
        norm_report: VoicingNormReport,
        *,
        temperature_override: float | None = None,
        free_energy_threshold_override: float | None = None,
    ) -> AcousticsRankResult:
        """Compute raw acoustic logits, shifted Softmax probs, and OOD free-energy gate."""
        temp = self.resolve_temperature(context.repertoire_period, temperature_override)
        energy_limit = (
            self._free_energy_threshold
            if free_energy_threshold_override is None
            else float(free_energy_threshold_override)
        )
        cache_key = self._make_cache_key(context, booths, temp, energy_limit)
        cached = self._cache.get(cache_key)
        if cached is not None and cached.config_hash == self._config_hash:
            self._cache_meta = CalibrationCacheEntry(
                config_hash=self._cache_meta.config_hash,
                policy_version=self._cache_meta.policy_version,
                temperature=self._cache_meta.temperature,
                free_energy_threshold=self._cache_meta.free_energy_threshold,
                min_domain_coverage=self._cache_meta.min_domain_coverage,
                hits=self._cache_meta.hits + 1,
            )
            return AcousticsRankResult(
                request_id=cached.request_id,
                config_hash=cached.config_hash,
                temperature=cached.temperature,
                log_sum_exp=cached.log_sum_exp,
                free_energy=cached.free_energy,
                ood_rejected=cached.ood_rejected,
                rejection_reason=cached.rejection_reason,
                ranked_booths=cached.ranked_booths,
                cache_hit=True,
                diagnostic_codes=cached.diagnostic_codes,
            )

        diag_codes: list[str] = list(norm_report.diagnostic_codes)
        if context.diagnostics.anomaly_hits > 0 or context.diagnostics.domain_coverage < self._min_domain_coverage:
            diag_codes.append("OOD_LOW_DOMAIN_COVERAGE")
            result = AcousticsRankResult(
                request_id=context.request_id,
                config_hash=self._config_hash,
                temperature=temp,
                log_sum_exp=float("-inf"),
                free_energy=float("inf"),
                ood_rejected=True,
                rejection_reason="OOD_LOW_DOMAIN_COVERAGE",
                ranked_booths=(),
                cache_hit=False,
                diagnostic_codes=tuple(dict.fromkeys(diag_codes)),
            )
            self._cache[cache_key] = result
            return result

        if not booths:
            diag_codes.append("EMPTY_CANDIDATE_POOL")
            result = AcousticsRankResult(
                request_id=context.request_id,
                config_hash=self._config_hash,
                temperature=temp,
                log_sum_exp=float("-inf"),
                free_energy=float("inf"),
                ood_rejected=True,
                rejection_reason="EMPTY_CANDIDATE_POOL",
                ranked_booths=(),
                cache_hit=False,
                diagnostic_codes=tuple(dict.fromkeys(diag_codes)),
            )
            self._cache[cache_key] = result
            return result

        z_by_booth = {item.booth_id: item.z_scores for item in norm_report.normalized_booths}
        raw_entries: list[tuple[BoothCandidate, float, tuple[str, ...]]] = []
        for booth in booths:
            z_map = z_by_booth.get(booth.booth_id, {})
            logit, reasons = self._compute_booth_logit(context, booth, z_map)
            raw_entries.append((booth, logit, reasons))

        logits = [entry[1] for entry in raw_entries]
        lse = self.shifted_logsumexp(logits, temp)
        free_energy = -temp * lse
        probs = self.shifted_softmax(logits, temp)

        if free_energy > energy_limit:
            diag_codes.append("OOD_FREE_ENERGY_EXCEEDED")
            result = AcousticsRankResult(
                request_id=context.request_id,
                config_hash=self._config_hash,
                temperature=temp,
                log_sum_exp=lse,
                free_energy=free_energy,
                ood_rejected=True,
                rejection_reason="OOD_FREE_ENERGY_EXCEEDED",
                ranked_booths=(),
                cache_hit=False,
                diagnostic_codes=tuple(dict.fromkeys(diag_codes)),
            )
            self._cache[cache_key] = result
            return result

        scored = [
            (booth, logit, prob, reasons)
            for (booth, logit, reasons), prob in zip(raw_entries, probs)
        ]
        scored.sort(key=lambda row: (-row[1], row[0].booth_id))

        ranked_booths = tuple(
            RankedBoothScore(
                booth_id=booth.booth_id,
                maker=booth.maker,
                tone_family=booth.tone_family,
                raw_logit=round(logit, 8),
                calibrated_prob=round(prob, 10),
                hours_since_tuning=booth.hours_since_tuning,
                rank=idx + 1,
                reason_tags=reasons,
            )
            for idx, (booth, logit, prob, reasons) in enumerate(scored)
        )

        result = AcousticsRankResult(
            request_id=context.request_id,
            config_hash=self._config_hash,
            temperature=temp,
            log_sum_exp=round(lse, 8),
            free_energy=round(free_energy, 8),
            ood_rejected=False,
            rejection_reason=None,
            ranked_booths=ranked_booths,
            cache_hit=False,
            diagnostic_codes=tuple(dict.fromkeys(diag_codes)),
        )
        self._cache[cache_key] = result
        return result

    def _compute_booth_logit(
        self,
        context: PianistContext,
        booth: BoothCandidate,
        z_scores: Mapping[str, float],
    ) -> tuple[float, tuple[str, ...]]:
        w = self.weights
        reasons: list[str] = []
        logit = 0.0

        if context.repertoire_period in booth.supported_periods:
            logit += w.period_match_bonus
            reasons.append("period_match")
        else:
            logit -= 0.9

        if context.preferred_maker == booth.maker:
            logit += w.preferred_maker_bonus
            reasons.append("maker_match")
        elif context.preferred_maker == "any":
            logit += 0.4

        rt60_diff = abs(booth.rt60_sec - context.target_rt60_sec)
        logit -= w.rt60_distance_penalty * rt60_diff
        if rt60_diff <= 0.10:
            reasons.append("rt60_close")

        stc_margin = booth.isolation_stc - context.min_isolation_stc
        if stc_margin >= 0.0:
            logit += w.isolation_margin_weight * min(8.0, stc_margin)
            reasons.append("isolation_ok")
        else:
            logit -= w.isolation_deficit_penalty * abs(stc_margin)
            reasons.append("isolation_deficit")

        pedal_score = booth.pedal_precision * (0.5 + 0.5 * context.pedal_sensitivity)
        logit += w.pedal_alignment_weight * pedal_score

        z_pedal = z_scores.get("pedal_precision", 0.0)
        z_stc = z_scores.get("isolation_stc", 0.0)
        logit += w.z_stability_weight * (0.6 * z_pedal + 0.4 * z_stc)

        return logit, tuple(reasons)

    def _make_cache_key(
        self,
        context: PianistContext,
        booths: Sequence[BoothCandidate],
        temp: float,
        energy_limit: float,
    ) -> str:
        booth_sig = ",".join(
            f"{b.booth_id}:{b.hours_since_tuning:.2f}:{b.rt60_sec:.3f}"
            for b in booths
        )
        return (
            f"{self._config_hash}|{context.request_id}|{context.repertoire_period}|"
            f"{context.preferred_maker}|{context.target_rt60_sec:.3f}|{context.min_isolation_stc:.1f}|"
            f"{context.pedal_sensitivity:.3f}|{context.diagnostics.domain_coverage:.4f}|"
            f"{temp:.4f}|{energy_limit:.4f}|{booth_sig}"
        )
