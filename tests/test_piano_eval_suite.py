"""Unit tests for piano_eval_suite subpackage."""

from __future__ import annotations

import math
import unittest

from piano_booth_rank.piano_eval_suite import PianoEvalSuiteService


class TestPianoEvalSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = PianoEvalSuiteService()

    def test_computes_exact_ndcg_mrr_and_recall_for_hits(self) -> None:
        cases = [
            {
                "query_id": "Q1",
                "relevant_booths": ["B1", "B3"],
                "predicted_booths": [
                    {"booth_id": "B2", "maker": "yamaha", "tone_family": "bright_articulate"},
                    {"booth_id": "B1", "maker": "steinway", "tone_family": "warm_orchestral"},
                    {"booth_id": "B3", "maker": "bosendorfer", "tone_family": "viennese_dark"},
                ],
            }
        ]
        summary = self.evaluator.evaluate_cases(cases, k=3)
        expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
        expected_idcg = 1.0 + (1.0 / math.log2(3))
        self.assertAlmostEqual(summary.mean_ndcg_at_k, expected_dcg / expected_idcg, places=6)
        self.assertAlmostEqual(summary.mean_mrr, 0.5, places=6)
        self.assertAlmostEqual(summary.mean_recall_at_k, 1.0, places=6)

    def test_empty_relevant_set_is_bucketed_without_zero_division(self) -> None:
        cases = [
            {
                "query_id": "Q-EMPTY-REL",
                "relevant_booths": [],
                "predicted_booths": [
                    {"booth_id": "B1", "maker": "steinway", "tone_family": "warm_orchestral"}
                ],
            }
        ]
        summary = self.evaluator.evaluate_cases(cases, k=3)
        self.assertEqual(summary.bucket_counts.empty_relevant_set, 1)
        self.assertEqual(summary.bucket_counts.evaluated_cases, 0)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)
        self.assertIn("EMPTY_RELEVANT_SET", summary.diagnostic_codes)
        self.assertIsNone(summary.case_results[0].ndcg_at_k)

    def test_empty_predictions_and_all_negative_buckets_handled_explicitly(self) -> None:
        cases = [
            {
                "query_id": "Q-EMPTY-PRED",
                "relevant_booths": ["B1"],
                "predicted_booths": [],
            },
            {
                "query_id": "Q-ALL-NEG",
                "relevant_booths": ["B9"],
                "predicted_booths": [
                    {"booth_id": "B1", "maker": "steinway", "tone_family": "warm_orchestral"},
                    {"booth_id": "B2", "maker": "yamaha", "tone_family": "bright_articulate"},
                ],
            },
        ]
        summary = self.evaluator.evaluate_cases(cases, k=3)
        self.assertEqual(summary.bucket_counts.empty_predictions, 1)
        self.assertEqual(summary.bucket_counts.all_negative_bucket, 1)
        self.assertEqual(summary.bucket_counts.evaluated_cases, 2)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)
        self.assertEqual(summary.mean_mrr, 0.0)

    def test_maker_shannon_entropy_reflects_brand_diversity(self) -> None:
        uniform_case = {
            "query_id": "Q-DIV",
            "relevant_booths": ["B1"],
            "predicted_booths": [
                {"booth_id": "B1", "maker": "steinway", "tone_family": "warm_orchestral"},
                {"booth_id": "B2", "maker": "bosendorfer", "tone_family": "viennese_dark"},
                {"booth_id": "B3", "maker": "yamaha", "tone_family": "bright_articulate"},
                {"booth_id": "B4", "maker": "fazioli", "tone_family": "crystalline_dynamic"},
            ],
        }
        mono_case = {
            "query_id": "Q-MONO",
            "relevant_booths": ["B1"],
            "predicted_booths": [
                {"booth_id": "B1", "maker": "steinway", "tone_family": "warm_orchestral"},
                {"booth_id": "B2", "maker": "steinway", "tone_family": "warm_orchestral"},
                {"booth_id": "B3", "maker": "steinway", "tone_family": "warm_orchestral"},
                {"booth_id": "B4", "maker": "steinway", "tone_family": "warm_orchestral"},
            ],
        }
        div_summary = self.evaluator.evaluate_cases([uniform_case], k=4)
        mono_summary = self.evaluator.evaluate_cases([mono_case], k=4)
        self.assertAlmostEqual(div_summary.mean_maker_entropy, 2.0, places=6)
        self.assertAlmostEqual(mono_summary.mean_maker_entropy, 0.0, places=6)
        self.assertEqual(div_summary.case_results[0].distinct_tone_families, 4)

    def test_mrr_scans_full_prediction_list_beyond_k(self) -> None:
        cases = [
            {
                "query_id": "Q-DEEP-HIT",
                "relevant_booths": ["B4"],
                "predicted_booths": [
                    {"booth_id": "B1", "maker": "steinway"},
                    {"booth_id": "B2", "maker": "yamaha"},
                    {"booth_id": "B3", "maker": "bosendorfer"},
                    {"booth_id": "B4", "maker": "fazioli"},
                ],
            }
        ]
        summary = self.evaluator.evaluate_cases(cases, k=2)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)
        self.assertAlmostEqual(summary.mean_mrr, 0.25, places=6)

    def test_empty_case_list_returns_zero_metrics(self) -> None:
        summary = self.evaluator.evaluate_cases([], k=3)
        self.assertEqual(summary.bucket_counts.total_cases, 0)
        self.assertEqual(summary.mean_ndcg_at_k, 0.0)
        self.assertEqual(summary.mean_mrr, 0.0)

    def test_mixed_valid_and_empty_relevant_cases_exclude_empty_from_denominator(self) -> None:
        cases = [
            {
                "query_id": "Q-HIT",
                "relevant_booths": ["B1"],
                "predicted_booths": [{"booth_id": "B1", "maker": "steinway"}],
            },
            {
                "query_id": "Q-NO-REL",
                "relevant_booths": [],
                "predicted_booths": [{"booth_id": "B2", "maker": "yamaha"}],
            },
        ]
        summary = self.evaluator.evaluate_cases(cases, k=3)
        self.assertEqual(summary.bucket_counts.evaluated_cases, 1)
        self.assertAlmostEqual(summary.mean_ndcg_at_k, 1.0, places=6)
        self.assertAlmostEqual(summary.mean_mrr, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
