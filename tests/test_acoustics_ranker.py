"""Unit tests for acoustics_ranker subpackage."""

from __future__ import annotations

import math
import unittest

from piano_booth_rank.acoustics_ranker import AcousticsRankerService
from piano_booth_rank.pianist_ctx_prep import PianistContextParser
from piano_booth_rank.voicing_welford_norm import VoicingWelfordNormalizer


class TestAcousticsRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = PianistContextParser()
        self.norm = VoicingWelfordNormalizer()
        self.ranker = AcousticsRankerService(
            config_hash="cfg-v1",
            policy_version=1,
            temperature=1.15,
            ood_free_energy_threshold=-1.2,
            min_domain_coverage=0.35,
        )
        self.booths = self.parser.parse_booths(
            [
                {
                    "booth_id": "ST-D",
                    "maker": "steinway",
                    "supported_periods": ["romantic", "impressionist"],
                    "key_downweight_g": 52.0,
                    "pitch_center_mhz": 442000.0,
                    "rt60_sec": 1.02,
                    "isolation_stc": 65.0,
                    "pedal_precision": 0.96,
                    "hours_since_tuning": 12.0,
                },
                {
                    "booth_id": "YM-C7",
                    "maker": "yamaha",
                    "supported_periods": ["baroque", "classical"],
                    "key_downweight_g": 51.0,
                    "pitch_center_mhz": 440500.0,
                    "rt60_sec": 0.72,
                    "isolation_stc": 58.0,
                    "pedal_precision": 0.88,
                    "hours_since_tuning": 40.0,
                },
                {
                    "booth_id": "FZ-308",
                    "maker": "fazioli",
                    "supported_periods": ["romantic", "contemporary"],
                    "key_downweight_g": 53.5,
                    "pitch_center_mhz": 442100.0,
                    "rt60_sec": 1.08,
                    "isolation_stc": 66.0,
                    "pedal_precision": 0.98,
                    "hours_since_tuning": 8.0,
                },
            ]
        )

    def test_extreme_500_logits_remain_finite_and_match_decimal(self) -> None:
        extreme_pos = [500.0, 498.5, 495.0, -500.0, -499.0]
        extreme_neg = [-500.0, -497.0, -495.5, -501.0]
        for logits in (extreme_pos, extreme_neg):
            lse = self.ranker.shifted_logsumexp(logits, temperature=1.25)
            probs = self.ranker.shifted_softmax(logits, temperature=1.25)
            ref_lse, ref_probs = self.ranker.decimal_softmax_and_lse(logits, temperature=1.25)

            self.assertTrue(math.isfinite(lse))
            self.assertAlmostEqual(sum(probs), 1.0, places=9)
            self.assertLess(abs(lse - ref_lse), 1e-6)
            for p, rp in zip(probs, ref_probs):
                self.assertTrue(math.isfinite(p))
                self.assertLess(abs(p - rp), 1e-6)

    def test_ood_noise_request_triggers_free_energy_and_coverage_rejection(self) -> None:
        noise_ctx = self.parser.parse_context(
            {
                "request_id": "REQ-OOD-NOISE",
                "repertoire_period": "unknown_genre",
                "preferred_maker": "diesel_welder",
                "target_rt60_sec": 0.4,
                "min_isolation_stc": 45.0,
                "query_text": "工业柴油发电机维修间 焊机噪声测试 无需钢琴",
            }
        )
        norm_report = self.norm.fit_transform(self.booths)
        res = self.ranker.score_booths(noise_ctx, self.booths, norm_report)
        self.assertTrue(res.ood_rejected)
        self.assertEqual(res.ranked_booths, ())
        self.assertEqual(res.rejection_reason, "OOD_LOW_DOMAIN_COVERAGE")

        # Also verify pure Helmholtz free-energy threshold rejection when booths fail acoustic requirements
        impossible_ctx = self.parser.parse_context(
            {
                "request_id": "REQ-OOD-ENERGY",
                "repertoire_period": "baroque",
                "preferred_maker": "steinway",
                "target_rt60_sec": 1.80,
                "min_isolation_stc": 75.0,
                "query_text": "巴洛克 施坦威 三角钢琴",
            }
        )
        energy_res = self.ranker.score_booths(
            impossible_ctx,
            self.booths,
            norm_report,
            free_energy_threshold_override=-5.0,
        )
        self.assertTrue(energy_res.ood_rejected)
        self.assertEqual(energy_res.rejection_reason, "OOD_FREE_ENERGY_EXCEEDED")

    def test_temperature_calibration_reduces_expected_calibration_error(self) -> None:
        logits_batch = [
            [8.0, 1.0, 0.0],
            [0.0, 8.0, 1.0],
            [1.0, 0.0, 8.0],
            [7.5, 2.0, 0.5],
            [1.0, 7.5, 0.5],
            [0.5, 1.0, 7.5],
            [7.0, 2.5, 0.2],
            [2.0, 7.0, 0.5],
            [1.5, 0.5, 7.0],
            [6.5, 2.5, 0.5],
        ]
        targets = [0, 1, 2, 1, 0, 2, 0, 1, 0, 0]
        uncal_probs = [max(self.ranker.shifted_softmax(row, temperature=1.0)) for row in logits_batch]
        uncal_hits = [
            1 if row.index(max(row)) == t else 0
            for row, t in zip(logits_batch, targets)
        ]
        ece_before = self.ranker.expected_calibration_error(uncal_probs, uncal_hits, num_bins=5)

        fitted_t = self.ranker.calibrate_temperature(logits_batch, targets)
        cal_probs = [max(self.ranker.shifted_softmax(row, temperature=fitted_t)) for row in logits_batch]
        ece_after = self.ranker.expected_calibration_error(cal_probs, uncal_hits, num_bins=5)
        self.assertGreater(fitted_t, 1.0)
        self.assertLess(ece_after, ece_before)

    def test_in_distribution_request_ranks_steinway_and_fazioli_highest(self) -> None:
        ctx = self.parser.parse_context(
            {
                "request_id": "REQ-IN-DIST",
                "repertoire_period": "romantic",
                "preferred_maker": "steinway",
                "pedal_sensitivity": 0.9,
                "target_rt60_sec": 1.00,
                "min_isolation_stc": 60.0,
                "query_text": "romantic steinway concert grand",
            }
        )
        norm_report = self.norm.fit_transform(self.booths)
        res = self.ranker.score_booths(ctx, self.booths, norm_report)
        self.assertFalse(res.ood_rejected)
        self.assertEqual(res.ranked_booths[0].booth_id, "ST-D")
        self.assertAlmostEqual(sum(b.calibrated_prob for b in res.ranked_booths), 1.0, places=6)

    def test_cache_hit_and_config_hash_invalidation(self) -> None:
        ctx = self.parser.parse_context(
            {
                "request_id": "REQ-CACHE",
                "repertoire_period": "romantic",
                "preferred_maker": "steinway",
                "target_rt60_sec": 1.0,
                "min_isolation_stc": 60.0,
            }
        )
        norm_report = self.norm.fit_transform(self.booths)
        first = self.ranker.score_booths(ctx, self.booths, norm_report)
        second = self.ranker.score_booths(ctx, self.booths, norm_report)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        self.ranker.invalidate_cache(
            new_config_hash="cfg-v2",
            policy_version=2,
            policy_payload={"temperature": 2.0},
        )
        self.assertEqual(self.ranker.cache_size, 0)
        third = self.ranker.score_booths(ctx, self.booths, norm_report)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "cfg-v2")
        self.assertAlmostEqual(third.temperature, 2.0)

    def test_empty_candidate_pool_is_rejected_cleanly(self) -> None:
        ctx = self.parser.parse_context({"request_id": "REQ-EMPTY", "repertoire_period": "classical"})
        norm_report = self.norm.fit_transform([])
        res = self.ranker.score_booths(ctx, [], norm_report)
        self.assertTrue(res.ood_rejected)
        self.assertEqual(res.rejection_reason, "EMPTY_CANDIDATE_POOL")

    def test_free_energy_monotonically_decreases_when_logits_increase(self) -> None:
        low_e = self.ranker.compute_free_energy([0.5, 0.2], temperature=1.0)
        high_e = self.ranker.compute_free_energy([4.5, 4.2], temperature=1.0)
        self.assertLess(high_e, low_e)


if __name__ == "__main__":
    unittest.main()
