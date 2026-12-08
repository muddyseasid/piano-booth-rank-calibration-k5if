"""Unit tests for voicing_welford_norm subpackage."""

from __future__ import annotations

import math
import unittest

from piano_booth_rank.voicing_welford_norm import VoicingWelfordNormalizer, WelfordAccumulatorState


class TestVoicingWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = VoicingWelfordNormalizer()

    def test_large_baseline_offset_prevents_negative_variance_and_matches_decimal(self) -> None:
        booths = [
            {
                "booth_id": f"B-{i}",
                "key_downweight_g": 51.0 + 0.5 * i,
                "pitch_center_mhz": 1_000_000.0 + 0.01 * i,
                "rt60_sec": 0.85 + 0.02 * i,
                "isolation_stc": 60.0 + i,
                "pedal_precision": 0.90 + 0.01 * i,
            }
            for i in range(6)
        ]
        report = self.normalizer.fit_transform(booths)
        pitch_stats = report.stats_by_feature["pitch_center_mhz"]
        self.assertGreater(pitch_stats.variance, 0.0)
        self.assertFalse(pitch_stats.is_constant)
        self.assertGreaterEqual(report.max_abs_baseline, 1_000_000.0)

        raw_pitches = [b["pitch_center_mhz"] for b in booths]
        ref_mean, ref_var, ref_zs = self.normalizer.normalize_decimal_reference(raw_pitches)
        self.assertLess(abs(pitch_stats.mean - ref_mean), 1e-6)
        self.assertLess(abs(pitch_stats.variance - ref_var), 1e-9)
        for row, expected_z in zip(report.normalized_booths, ref_zs):
            self.assertTrue(math.isfinite(row.z_scores["pitch_center_mhz"]))
            self.assertLess(abs(row.z_scores["pitch_center_mhz"] - expected_z), 1e-6)

    def test_constant_feature_row_zero_variance_does_not_divide_by_zero(self) -> None:
        booths = [
            {
                "booth_id": "CONST-1",
                "key_downweight_g": 52.0,
                "pitch_center_mhz": 442000.0,
                "rt60_sec": 0.95,
                "isolation_stc": 62.0,
                "pedal_precision": 0.91,
            },
            {
                "booth_id": "CONST-2",
                "key_downweight_g": 52.0,
                "pitch_center_mhz": 442000.0,
                "rt60_sec": 0.85,
                "isolation_stc": 62.0,
                "pedal_precision": 0.94,
            },
        ]
        report = self.normalizer.fit_transform(booths)
        self.assertIn("key_downweight_g", report.constant_features)
        self.assertIn("pitch_center_mhz", report.constant_features)
        self.assertIn("isolation_stc", report.constant_features)
        self.assertIn("CONSTANT_FEATURE_ZERO_VAR", report.diagnostic_codes)
        for row in report.normalized_booths:
            self.assertEqual(row.z_scores["key_downweight_g"], 0.0)
            self.assertEqual(row.z_scores["pitch_center_mhz"], 0.0)
            self.assertEqual(row.z_scores["isolation_stc"], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in row.z_scores.values()))

    def test_single_booth_input_returns_zero_z_scores_safely(self) -> None:
        report = self.normalizer.fit_transform(
            [
                {
                    "booth_id": "SINGLE-1",
                    "key_downweight_g": 53.0,
                    "pitch_center_mhz": 440000.0,
                    "rt60_sec": 1.0,
                    "isolation_stc": 64.0,
                    "pedal_precision": 0.95,
                }
            ]
        )
        self.assertEqual(len(report.constant_features), 5)
        self.assertEqual(report.normalized_booths[0].z_scores["rt60_sec"], 0.0)

    def test_parallel_welford_merge_matches_sequential_pass(self) -> None:
        values = [1e6 + 0.003, 1e6 + 0.019, 1e6 + 0.007, 1e6 + 0.031, 1e6 + 0.011]
        seq = WelfordAccumulatorState()
        for v in values:
            self.normalizer.update_state(seq, v)

        left = WelfordAccumulatorState()
        for v in values[:2]:
            self.normalizer.update_state(left, v)
        right = WelfordAccumulatorState()
        for v in values[2:]:
            self.normalizer.update_state(right, v)
        merged = self.normalizer.merge_states(left, right)

        seq_stats = self.normalizer.finalize_state("pitch", seq)
        merged_stats = self.normalizer.finalize_state("pitch", merged)
        self.assertLess(abs(seq_stats.mean - merged_stats.mean), 1e-9)
        self.assertLess(abs(seq_stats.variance - merged_stats.variance), 1e-12)

    def test_empty_input_produces_empty_report_without_error(self) -> None:
        report = self.normalizer.fit_transform([])
        self.assertEqual(report.normalized_booths, ())
        self.assertEqual(report.stats_by_feature["rt60_sec"].count, 0)

    def test_rejects_non_finite_feature_values(self) -> None:
        with self.assertRaises(ValueError):
            self.normalizer.fit_transform(
                [
                    {
                        "booth_id": "NAN-1",
                        "key_downweight_g": float("nan"),
                        "pitch_center_mhz": 440000.0,
                        "rt60_sec": 0.9,
                        "isolation_stc": 60.0,
                        "pedal_precision": 0.9,
                    }
                ]
            )

    def test_population_ddof_zero_matches_decimal_reference(self) -> None:
        pop_norm = VoicingWelfordNormalizer(ddof=0)
        vals = [49.5, 51.0, 52.5, 54.0]
        booths = [
            {
                "booth_id": f"P-{i}",
                "key_downweight_g": v,
                "pitch_center_mhz": 440000.0 + i * 100.0,
                "rt60_sec": 0.8 + i * 0.05,
                "isolation_stc": 58.0 + i,
                "pedal_precision": 0.88 + i * 0.02,
            }
            for i, v in enumerate(vals)
        ]
        report = pop_norm.fit_transform(booths)
        ref_mean, ref_var, ref_zs = pop_norm.normalize_decimal_reference(vals)
        st = report.stats_by_feature["key_downweight_g"]
        self.assertLess(abs(st.mean - ref_mean), 1e-9)
        self.assertLess(abs(st.variance - ref_var), 1e-9)
        for row, rz in zip(report.normalized_booths, ref_zs):
            self.assertLess(abs(row.z_scores["key_downweight_g"] - rz), 1e-9)


if __name__ == "__main__":
    unittest.main()
