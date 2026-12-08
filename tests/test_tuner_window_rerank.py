"""Unit tests for tuner_window_rerank subpackage."""

from __future__ import annotations

import unittest

from piano_booth_rank.tuner_window_rerank import (
    BatchedRerankRequest,
    MaintenanceWindow,
    RerankCandidateInput,
    TunerWindowRerankService,
)


class TestTunerWindowRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.windows = [
            MaintenanceWindow("TW-1", "BOOTH-A01", 540, 600),
            MaintenanceWindow("TW-2", "BOOTH-A01", 660, 720),
            MaintenanceWindow("TW-3", "BOOTH-B02", 585, 630),
        ]
        self.service = TunerWindowRerankService(
            config_hash="cfg-v1",
            policy_version=1,
            half_life_hours=72.0,
            maintenance_windows=self.windows,
        )

    def test_half_open_maintenance_window_allows_exact_boundary(self) -> None:
        cands = [
            RerankCandidateInput("BOOTH-A01", "steinway", "warm_orchestral", 2.5, 10.0),
            RerankCandidateInput("BOOTH-B02", "bosendorfer", "viennese_dark", 2.2, 20.0),
        ]
        # [600, 660) sits cleanly between [540, 600) and [660, 720) for BOOTH-A01
        res = self.service.rerank_single(
            request_id="REQ-EXACT",
            slot_start_min=600,
            slot_end_min=660,
            candidates=cands,
        )
        kept_ids = [b.booth_id for b in res.kept_booths]
        excluded_ids = [b.booth_id for b in res.excluded_booths]
        self.assertEqual(kept_ids, ["BOOTH-A01"])
        self.assertEqual(excluded_ids, ["BOOTH-B02"])

    def test_one_minute_overlap_excludes_booth(self) -> None:
        cands = [RerankCandidateInput("BOOTH-A01", "steinway", "warm_orchestral", 2.5, 10.0)]
        res = self.service.rerank_single(
            request_id="REQ-OVERLAP",
            slot_start_min=599,
            slot_end_min=650,
            candidates=cands,
        )
        self.assertEqual(res.kept_booths, ())
        self.assertEqual(len(res.excluded_booths), 1)
        self.assertEqual(res.excluded_booths[0].window_id, "TW-1")
        self.assertIn("ALL_BOOTHS_IN_MAINTENANCE", res.diagnostic_codes)

    def test_tuning_stability_decay_prefers_recently_tuned_equal_base_booths(self) -> None:
        cands = [
            RerankCandidateInput("OLD-TUNE", "yamaha", "bright_articulate", 2.0, 144.0),
            RerankCandidateInput("FRESH-TUNE", "steinway", "warm_orchestral", 2.0, 4.0),
        ]
        res = self.service.rerank_single(
            request_id="REQ-DECAY",
            slot_start_min=800,
            slot_end_min=860,
            candidates=cands,
        )
        self.assertEqual(res.kept_booths[0].booth_id, "FRESH-TUNE")
        self.assertGreater(
            res.kept_booths[0].tuning_stability_factor,
            res.kept_booths[1].tuning_stability_factor,
        )

    def test_batch_invariance_matches_single_request_within_1e_6(self) -> None:
        req1_cands = [
            RerankCandidateInput("BOOTH-C01", "yamaha", "bright_articulate", 3.1, 12.0, True),
            RerankCandidateInput("BOOTH-D02", "fazioli", "crystalline_dynamic", 2.9, 36.0, True),
        ]
        req2_cands = [
            RerankCandidateInput("BOOTH-A01", "steinway", "warm_orchestral", 4.0, 8.0, True),
            RerankCandidateInput("BOOTH-C02", "yamaha", "bright_articulate", 1.8, 52.0, True),
            RerankCandidateInput("BOOTH-B01", "bosendorfer", "viennese_dark", 3.4, 18.0, True),
        ]

        single_1 = self.service.rerank_single(
            request_id="R1",
            slot_start_min=780,
            slot_end_min=840,
            candidates=req1_cands,
        )
        single_2 = self.service.rerank_single(
            request_id="R2",
            slot_start_min=600,
            slot_end_min=660,
            candidates=req2_cands,
        )

        # Build mixed-length padded batch of 8 requests with invalid masked padding entries
        pad = RerankCandidateInput("PAD-DUMMY", "steinway", "warm_orchestral", 999.0, 0.0, False)
        batch_reqs = [
            BatchedRerankRequest("R1", 780, 840, tuple(req1_cands) + (pad,) * 6),
            BatchedRerankRequest("R2", 600, 660, tuple(req2_cands) + (pad,) * 2),
        ] + [
            BatchedRerankRequest(f"R-FILL-{i}", 780, 840, (req1_cands[0],) + (pad,) * (i + 1))
            for i in range(6)
        ]

        batch_out = self.service.rerank_batch(batch_reqs)
        for s_res, b_res in zip((single_1, single_2), batch_out[:2]):
            self.assertEqual(len(s_res.kept_booths), len(b_res.kept_booths))
            for s_item, b_item in zip(s_res.kept_booths, b_res.kept_booths):
                self.assertEqual(s_item.booth_id, b_item.booth_id)
                self.assertLess(abs(s_item.final_score - b_item.final_score), 1e-6)

    def test_cache_invalidation_updates_half_life_and_windows(self) -> None:
        self.service.invalidate_cache(
            new_config_hash="cfg-v2",
            policy_version=2,
            policy_payload={
                "tuner_decay_half_life_hours": 24.0,
                "maintenance_windows": [
                    {"window_id": "TW-NEW", "booth_id": "BOOTH-C01", "start_min": 600, "end_min": 660}
                ],
            },
        )
        self.assertEqual(self.service.config_hash, "cfg-v2")
        self.assertAlmostEqual(self.service.half_life_hours, 24.0)
        res = self.service.rerank_single(
            request_id="REQ-INV",
            slot_start_min=600,
            slot_end_min=660,
            candidates=[RerankCandidateInput("BOOTH-C01", "yamaha", "bright_articulate", 3.0, 24.0)],
        )
        self.assertEqual(len(res.excluded_booths), 1)
        self.assertEqual(res.config_hash, "cfg-v2")

    def test_rejects_invalid_booking_slot_and_invalid_maintenance_window(self) -> None:
        with self.assertRaises(ValueError):
            self.service.rerank_single(
                request_id="BAD-SLOT",
                slot_start_min=660,
                slot_end_min=600,
                candidates=[],
            )
        with self.assertRaises(ValueError):
            TunerWindowRerankService(
                maintenance_windows=[MaintenanceWindow("BAD-W", "B1", 600, 600)]
            )

    def test_all_masked_out_candidates_yield_empty_kept_list(self) -> None:
        res = self.service.rerank_single(
            request_id="REQ-MASKED",
            slot_start_min=600,
            slot_end_min=660,
            candidates=[RerankCandidateInput("PAD-1", "steinway", "warm_orchestral", 5.0, 0.0, False)],
        )
        self.assertEqual(res.kept_booths, ())


if __name__ == "__main__":
    unittest.main()
