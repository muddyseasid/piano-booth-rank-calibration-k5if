"""Unit tests for pianist_ctx_prep subpackage."""

from __future__ import annotations

import unittest

from piano_booth_rank.pianist_ctx_prep import ContextValidationError, PianistContextParser


class TestPianistCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = PianistContextParser()

    def test_parses_chinese_aliases_and_nfkc_fullwidth_fields(self) -> None:
        ctx = self.parser.parse_context(
            {
                "request_id": "\ufeffＲＥＱ－００１",
                "repertoire_period": "浪漫派",
                "pedal_sensitivity": "high",
                "preferred_maker": "施坦威",
                "target_rt60_ms": 960,
                "min_isolation_stc": 60,
                "slot_start_min": "10:00",
                "slot_end_min": "11:00",
                "query_text": "浪漫派 施坦威 三角钢琴 延音踏板细腻",
            }
        )
        self.assertEqual(ctx.request_id, "REQ-001")
        self.assertEqual(ctx.repertoire_period, "romantic")
        self.assertEqual(ctx.preferred_maker, "steinway")
        self.assertAlmostEqual(ctx.pedal_sensitivity, 0.88)
        self.assertAlmostEqual(ctx.target_rt60_sec, 0.96)
        self.assertEqual((ctx.slot_start_min, ctx.slot_end_min), (600, 660))
        self.assertGreaterEqual(ctx.diagnostics.domain_coverage, 0.7)

    def test_parses_bosendorfer_umlaut_and_rt60_ms_inferred(self) -> None:
        ctx = self.parser.parse_context(
            {
                "request_id": "REQ-BOS-01",
                "repertoire_period": "classical",
                "preferred_maker": "Bösendorfer",
                "target_rt60_sec": 820.0,
                "slot_start_min": 540,
                "slot_end_min": 600,
            }
        )
        self.assertEqual(ctx.preferred_maker, "bosendorfer")
        self.assertAlmostEqual(ctx.target_rt60_sec, 0.82)
        self.assertIn("target_rt60_sec_ms_inferred", ctx.diagnostics.normalized_fields)

    def test_rejects_empty_or_inverted_half_open_slot(self) -> None:
        with self.assertRaises(ContextValidationError) as err:
            self.parser.parse_context(
                {
                    "request_id": "REQ-BAD-SLOT",
                    "slot_start_min": 600,
                    "slot_end_min": 600,
                }
            )
        self.assertEqual(err.exception.code, "INVALID_TIME_WINDOW")

    def test_rejects_missing_request_id_and_boolean_numbers(self) -> None:
        with self.assertRaises(ContextValidationError) as missing_err:
            self.parser.parse_context({"request_id": "  \u200b "})
        self.assertEqual(missing_err.exception.code, "MISSING_REQUEST_ID")

        with self.assertRaises(ContextValidationError) as bool_err:
            self.parser.parse_context({"request_id": "REQ-BOOL", "pedal_sensitivity": True})
        self.assertEqual(bool_err.exception.code, "INVALID_PEDAL")

    def test_clamps_extreme_rt60_and_stc_with_warnings(self) -> None:
        ctx = self.parser.parse_context(
            {
                "request_id": "REQ-CLAMP",
                "repertoire_period": "baroque",
                "preferred_maker": "yamaha",
                "target_rt60_sec": 4.2,
                "min_isolation_stc": 25.0,
                "slot_start_min": 480,
                "slot_end_min": 540,
            }
        )
        self.assertAlmostEqual(ctx.target_rt60_sec, 1.80)
        self.assertAlmostEqual(ctx.min_isolation_stc, 40.0)
        self.assertEqual(len(ctx.diagnostics.warnings), 2)

    def test_detects_non_piano_anomaly_tokens_low_domain_coverage(self) -> None:
        ctx = self.parser.parse_context(
            {
                "request_id": "REQ-NOISE",
                "repertoire_period": "unknown_genre",
                "preferred_maker": "diesel_welder",
                "query_text": "工业柴油发电机维修间 焊机噪声测试 无需钢琴",
            }
        )
        self.assertGreater(ctx.diagnostics.anomaly_hits, 0)
        self.assertLess(ctx.diagnostics.domain_coverage, 0.2)

    def test_parse_booths_validates_duplicates_and_makers(self) -> None:
        booths = self.parser.parse_booths(
            [
                {"booth_id": "B1", "maker": "法齐奥里", "supported_periods": ["现代派"]},
                {"booth_id": "B2", "maker": "雅马哈", "supported_periods": ["巴洛克"]},
            ]
        )
        self.assertEqual(booths[0].maker, "fazioli")
        self.assertEqual(booths[0].tone_family, "crystalline_dynamic")
        self.assertEqual(booths[0].supported_periods, ("contemporary",))
        with self.assertRaises(ContextValidationError) as dup_err:
            self.parser.parse_booths(
                [
                    {"booth_id": "B1", "maker": "steinway"},
                    {"booth_id": "B1", "maker": "yamaha"},
                ]
            )
        self.assertEqual(dup_err.exception.code, "DUPLICATE_BOOTH_ID")


if __name__ == "__main__":
    unittest.main()
