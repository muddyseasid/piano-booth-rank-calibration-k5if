"""Unit tests for maker_tone_div_mixer subpackage."""

from __future__ import annotations

import unittest

from piano_booth_rank.maker_tone_div_mixer import MakerToneDivMixerService


class TestMakerToneDivMixer(unittest.TestCase):
    def setUp(self) -> None:
        self.mixer = MakerToneDivMixerService(default_window_size=3, default_max_same_maker=1)

    def test_largest_remainder_conserves_total_booth_quota_across_fractional_sizes(self) -> None:
        ratios = {
            "steinway": 0.35,
            "bosendorfer": 0.25,
            "yamaha": 0.25,
            "fazioli": 0.15,
        }
        for total in (1, 3, 5, 7, 9, 13, 17, 23):
            alloc = self.mixer.allocate_quotas(total, ratios)
            self.assertTrue(alloc.conserved)
            self.assertEqual(sum(alloc.quotas.values()), total)
            self.assertEqual(alloc.total_slots, total)

    def test_largest_remainder_tie_breaking_is_deterministic(self) -> None:
        ratios = {"steinway": 0.25, "bosendorfer": 0.25, "yamaha": 0.25, "fazioli": 0.25}
        alloc_a = self.mixer.allocate_quotas(6, ratios)
        alloc_b = self.mixer.allocate_quotas(6, dict(reversed(list(ratios.items()))))
        self.assertEqual(alloc_a.quotas, alloc_b.quotas)
        self.assertEqual(sum(alloc_a.quotas.values()), 6)
        self.assertEqual(alloc_a.quotas["bosendorfer"], 2)
        self.assertEqual(alloc_a.quotas["fazioli"], 2)

    def test_sliding_window_prevents_consecutive_identical_makers_and_tones(self) -> None:
        candidates = [
            {"booth_id": "S1", "maker": "steinway", "raw_logit": 5.0},
            {"booth_id": "S2", "maker": "steinway", "raw_logit": 4.9},
            {"booth_id": "S3", "maker": "steinway", "raw_logit": 4.8},
            {"booth_id": "B1", "maker": "bosendorfer", "raw_logit": 4.2},
            {"booth_id": "B2", "maker": "bosendorfer", "raw_logit": 4.1},
            {"booth_id": "Y1", "maker": "yamaha", "raw_logit": 3.9},
            {"booth_id": "Y2", "maker": "yamaha", "raw_logit": 3.8},
            {"booth_id": "F1", "maker": "fazioli", "raw_logit": 3.5},
        ]
        ratios = {"steinway": 0.35, "bosendorfer": 0.25, "yamaha": 0.25, "fazioli": 0.15}
        schedule = self.mixer.diversify(candidates, ratios, window_size=3, max_same_maker_per_window=1)
        self.assertEqual(len(schedule.items), 8)
        self.assertTrue(schedule.quota_allocation.conserved)
        self.assertEqual(schedule.consecutive_same_maker_count, 0)
        self.assertEqual(schedule.consecutive_same_tone_count, 0)
        self.assertEqual(schedule.distinct_makers, 4)

    def test_capacity_capped_allocation_still_conserves_available_total(self) -> None:
        ratios = {"steinway": 0.50, "bosendorfer": 0.20, "yamaha": 0.20, "fazioli": 0.10}
        avail = {"steinway": 1, "bosendorfer": 3, "yamaha": 3, "fazioli": 2}
        alloc = self.mixer.allocate_quotas(8, ratios, available_by_maker=avail)
        self.assertTrue(alloc.conserved)
        self.assertEqual(sum(alloc.quotas.values()), 8)
        self.assertLessEqual(alloc.quotas["steinway"], 1)

    def test_relaxed_fallback_never_drops_valid_booths_when_one_maker_dominates(self) -> None:
        candidates = [
            {"booth_id": f"S-{i}", "maker": "steinway", "raw_logit": 5.0 - 0.1 * i}
            for i in range(4)
        ] + [{"booth_id": "Y-1", "maker": "yamaha", "raw_logit": 2.0}]
        ratios = {"steinway": 0.80, "yamaha": 0.20}
        schedule = self.mixer.diversify(candidates, ratios, window_size=3, max_same_maker_per_window=1)
        self.assertEqual(len(schedule.items), 5)
        self.assertGreater(schedule.window_relaxed_picks, 0)
        self.assertIn("DIVERSITY_WINDOW_RELAXED", schedule.diagnostic_codes)

    def test_zero_slots_returns_empty_conserved_allocation(self) -> None:
        alloc = self.mixer.allocate_quotas(0, {"steinway": 0.5, "yamaha": 0.5})
        self.assertTrue(alloc.conserved)
        self.assertEqual(sum(alloc.quotas.values()), 0)

    def test_rejects_negative_slots_or_empty_ratios(self) -> None:
        with self.assertRaises(ValueError):
            self.mixer.allocate_quotas(-1, {"steinway": 1.0})
        with self.assertRaises(ValueError):
            self.mixer.allocate_quotas(3, {})


if __name__ == "__main__":
    unittest.main()
