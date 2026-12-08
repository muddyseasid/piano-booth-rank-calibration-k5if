"""Tests for era-temperature fitting, sharing decisions, gate, and release workflow."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from piano_booth_rank.acoustics_ranker import AcousticsRankerService
from piano_booth_rank.calibration_release.dataset import (
    audit_split_disjointness,
    load_dataset,
    parse_cases,
)
from piano_booth_rank.calibration_release.dataset_builder import (
    DEFAULT_SEED,
    build_annotated_dataset,
    write_dataset,
)
from piano_booth_rank.calibration_release.evaluation import (
    evaluate_release_gate,
)
from piano_booth_rank.calibration_release.fitting import (
    all_set_partitions,
    fit_temperature,
    fit_temperature_matches_repo_entry,
    select_grouping,
)
from piano_booth_rank.calibration_release.release import run_release
from piano_booth_rank.conservatory_vault import (
    ConservatoryVaultService,
    PolicyValidationError,
    StalePolicyVersionError,
)
from piano_booth_rank.piano_wal_db import PianoWalDatabase

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_samples(n: int, k: int, seed: int, t_star: float | None = None):
    """Build deterministic (logits, target) samples."""
    import random

    rng = random.Random(seed)
    rows = []
    targets = []
    for _ in range(n):
        logits = [rng.uniform(-2.0, 6.0) for _ in range(k)]
        if t_star is None:
            target = rng.randrange(k)
        else:
            probs = AcousticsRankerService.shifted_softmax(logits, temperature=t_star)
            target = rng.choices(range(k), weights=probs, k=1)[0]
        rows.append(logits)
        targets.append(target)
    return list(zip(rows, targets))


class TestDatasetCorpus(unittest.TestCase):
    def test_committed_corpus_is_valid_and_leakage_free(self) -> None:
        doc = load_dataset(ROOT / "sample_data" / "calibration_annotated_requests.json")
        cases = parse_cases(doc)
        audit = audit_split_disjointness(cases)
        self.assertTrue(audit["leakage_free"])
        self.assertEqual(audit["overlap_request_ids"], [])
        self.assertEqual(audit["fit_legitimate"], 107)
        self.assertEqual(audit["accept_legitimate"], 54)
        self.assertEqual(audit["accept_ood"], 8)
        # Every era has both fit and accept samples; cold eras are small.
        counts = audit["period_counts"]
        self.assertGreaterEqual(counts["romantic"]["fit"], 24)
        self.assertGreaterEqual(counts["classical"]["fit"], 24)
        self.assertLess(counts["impressionist"]["fit"], 12)
        self.assertLess(counts["contemporary"]["fit"], 12)
        self.assertLess(counts["baroque"]["fit"], 16)

    def test_builder_is_deterministic_and_small_profile_passes_audit(self) -> None:
        counts = {
            period: {"n_fit": 6, "n_accept": 3}
            for period in ("baroque", "classical", "romantic", "impressionist", "contemporary")
        }
        doc_a = build_annotated_dataset(seed=DEFAULT_SEED, counts=counts)
        doc_b = build_annotated_dataset(seed=DEFAULT_SEED, counts=counts)
        self.assertEqual(json.dumps(doc_a, ensure_ascii=False, sort_keys=True),
                         json.dumps(doc_b, ensure_ascii=False, sort_keys=True))
        cases = parse_cases(doc_a)
        audit = audit_split_disjointness(cases)
        self.assertTrue(audit["leakage_free"])
        self.assertEqual(audit["fit_legitimate"], 30)
        self.assertEqual(audit["accept_legitimate"], 15)
        self.assertEqual(audit["accept_ood"], 8)

    def test_duplicate_request_id_is_rejected_at_parse(self) -> None:
        from piano_booth_rank.calibration_release.dataset import DatasetError

        doc = build_annotated_dataset(counts={
            p: {"n_fit": 3, "n_accept": 2}
            for p in ("baroque", "classical", "romantic", "impressionist", "contemporary")
        })
        # Duplicate a request id across two cases (parser enforces global uniqueness).
        doc["cases"][0]["request_id"] = doc["cases"][1]["request_id"]
        doc["cases"][0]["request"]["request_id"] = doc["cases"][1]["request_id"]
        with self.assertRaises(DatasetError):
            parse_cases(doc)

    def test_split_audit_detects_cross_split_overlap_directly(self) -> None:
        from piano_booth_rank.calibration_release.contracts import AnnotatedCase

        shared = AnnotatedCase(
            request_id="REQ-X", split="fit", legitimate=True, period="romantic",
            request={"request_id": "REQ-X"}, label_booth_id="BOOTH-A01",
        )
        other = AnnotatedCase(
            request_id="REQ-X", split="accept", legitimate=True, period="romantic",
            request={"request_id": "REQ-X"}, label_booth_id="BOOTH-A01",
        )
        with self.assertRaises(Exception):
            audit_split_disjointness([shared, other])


class TestTemperatureFitting(unittest.TestCase):
    def test_grid_fit_matches_shipped_calibrator(self) -> None:
        samples = _synthetic_samples(40, 6, seed=11)
        rows = [s[0] for s in samples]
        targets = [s[1] for s in samples]
        self.assertTrue(fit_temperature_matches_repo_entry(rows, targets))
        t, nll = fit_temperature(rows, targets)
        self.assertTrue(0.10 <= t <= 6.0)
        self.assertGreater(nll, 0.0)

    def test_fit_recovers_known_temperature(self) -> None:
        samples = _synthetic_samples(240, 5, seed=23, t_star=1.35)
        rows = [s[0] for s in samples]
        targets = [s[1] for s in samples]
        t_hat, _ = fit_temperature(rows, targets)
        self.assertAlmostEqual(t_hat, 1.35, delta=0.35)

    def test_partition_count_is_bell_52(self) -> None:
        partitions = all_set_partitions(["baroque", "classical", "romantic", "impressionist", "contemporary"])
        self.assertEqual(len(partitions), 52)

    def test_select_grouping_forbids_cold_singleton(self) -> None:
        era_samples = {
            "romantic": _synthetic_samples(26, 9, seed=1),
            "classical": _synthetic_samples(26, 9, seed=2),
            "baroque": _synthetic_samples(6, 9, seed=3),
            "impressionist": _synthetic_samples(5, 9, seed=4),
            "contemporary": _synthetic_samples(6, 9, seed=5),
        }
        decision = select_grouping(
            era_samples, n_boot=8, cv_folds=2, cv_repeats=2, seed=7
        )
        self.assertEqual(set(decision.temperature_by_period), set(era_samples))
        cold = {"baroque", "impressionist", "contemporary"}
        for block in decision.selected.partition:
            if len(block) == 1:
                self.assertNotIn(block[0], cold, "cold era must not be a singleton group")
        # Deterministic.
        again = select_grouping(
            era_samples, n_boot=8, cv_folds=2, cv_repeats=2, seed=7
        )
        self.assertEqual(
            [list(b) for b in decision.selected.partition],
            [list(b) for b in again.selected.partition],
        )


class TestPeriodTemperaturePolicy(unittest.TestCase):
    def test_resolution_fallback_override_and_rollback_reset(self) -> None:
        ranker = AcousticsRankerService(temperature=1.15, temperature_by_period={"romantic": 1.74})
        self.assertAlmostEqual(ranker.resolve_temperature("romantic"), 1.74)
        self.assertAlmostEqual(ranker.resolve_temperature("classical"), 1.15)
        self.assertAlmostEqual(ranker.resolve_temperature("romantic", 1.3), 1.3)
        # Rollback payload without the map resets era grouping.
        ranker.invalidate_cache(
            new_config_hash="h-old", policy_version=1,
            policy_payload={"temperature": 1.15},
        )
        self.assertEqual(dict(ranker.temperature_by_period), {})
        self.assertAlmostEqual(ranker.resolve_temperature("romantic"), 1.15)
        # New policy map is picked up on broadcast.
        ranker.invalidate_cache(
            new_config_hash="h-new", policy_version=2,
            policy_payload={"temperature": 1.32, "temperature_by_period": {"romantic": 1.74}},
        )
        self.assertAlmostEqual(ranker.resolve_temperature("romantic"), 1.74)
        self.assertAlmostEqual(ranker.resolve_temperature("classical"), 1.32)

    def test_vault_validates_and_persists_period_map(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = PianoWalDatabase(Path(tmp) / "v.sqlite3")
            vault = ConservatoryVaultService(db, initial_policy={
                "policy_name": "test-policy",
                "temperature": 1.15,
                "ood_free_energy_threshold": -1.2,
                "min_domain_coverage": 0.35,
                "tone_window_size": 3,
                "max_same_maker_per_window": 1,
                "tuner_decay_half_life_hours": 72.0,
                "maker_target_ratios": {"steinway": 1.0},
                "maintenance_windows": [],
            })
            with self.assertRaises(PolicyValidationError):
                vault.publish_policy(
                    {"policy_name": "bad", "temperature": 1.0,
                     "maker_target_ratios": {"steinway": 1.0},
                     "temperature_by_period": {"blues": 1.2}},
                    expected_version=1,
                )
            with self.assertRaises(StalePolicyVersionError):
                vault.publish_policy(
                    {"policy_name": "stale", "temperature": 1.0,
                     "maker_target_ratios": {"steinway": 1.0}},
                    expected_version=99,
                )
            pub = vault.publish_policy(
                {"policy_name": "era-v2", "temperature": 1.32,
                 "maker_target_ratios": {"steinway": 1.0},
                 "temperature_by_period": {"romantic": 1.74, "classical": 1.04}},
                expected_version=1, author="test",
            )
            self.assertEqual(pub.snapshot.version, 2)
            self.assertEqual(
                pub.snapshot.payload["temperature_by_period"],
                {"romantic": 1.74, "classical": 1.04},
            )


class TestGate(unittest.TestCase):
    def _metrics(self, frr: float):
        from piano_booth_rank.calibration_release.contracts import VersionMetrics

        return VersionMetrics(
            version="x", total_cases=10, legitimate_cases=10,
            legitimate_rejected=round(frr * 10), false_rejection_rate=frr,
            ood_cases=0, ood_rejected=0, ood_rejection_recall=1.0,
            mean_label_nll=1.0, ece_top1=0.1, top1_accuracy=0.8,
            mrr=0.9, recall_at3=1.0,
        )

    def test_gate_passes_equal_frr_and_blocks_increase(self) -> None:
        passed = evaluate_release_gate(self._metrics(0.0), self._metrics(0.0))
        self.assertTrue(passed.passed)
        blocked = evaluate_release_gate(self._metrics(0.0), self._metrics(0.2))
        self.assertFalse(blocked.passed)
        self.assertTrue(blocked.self_check["counterfactual_blocks_release"])


class TestReleaseEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.counts = {
            period: {"n_fit": 6, "n_accept": 3}
            for period in ("baroque", "classical", "romantic", "impressionist", "contemporary")
        }
        self.doc = build_annotated_dataset(seed=DEFAULT_SEED, counts=self.counts)
        self.dataset_path = self.tmp_dir / "tiny_calib.json"
        write_dataset(self.dataset_path, self.doc)
        self.out_dir = self.tmp_dir / "reports"
        self.db_path = self.tmp_dir / "release.sqlite3"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_full_release_publishes_and_http_matches(self) -> None:
        outcome = run_release(
            dataset_path=self.dataset_path,
            out_dir=self.out_dir,
            db_path=self.db_path,
            reset_db=True,
            publish=True,
            http_check=True,
            n_boot=8,
            cv_folds=2,
            cv_repeats=2,
        )
        self.assertEqual(outcome.decision, "RELEASED", msg=outcome.error)
        self.assertTrue(outcome.json_path.exists())
        self.assertTrue(outcome.markdown_path.exists())
        report = outcome.report
        self.assertTrue(report["gate"]["passed"])
        self.assertEqual(report["gate"]["frr_old"], 0.0)
        self.assertEqual(report["gate"]["frr_new"], 0.0)
        self.assertTrue(report["http_consistency"]["old"]["all_match"])
        self.assertTrue(report["http_consistency"]["new"]["all_match"])
        self.assertTrue(report["preview_official_consistency"]["all_match"])
        self.assertEqual(report["switch"]["stale_drill"]["error_code"], "STALE_POLICY_VERSION")
        self.assertEqual(report["switch"]["publish"]["version"], 2)
        # 23 accept cases = 15 legitimate + 8 OOD, each with old/new rows.
        self.assertEqual(len(report["rows_old"]), 23)
        self.assertEqual(len(report["rows_new"]), 23)
        # Published policy carries the era map and is persisted.
        policy = json.loads(outcome.policy_path.read_text(encoding="utf-8"))
        self.assertEqual(set(policy["temperature_by_period"]),
                         {"baroque", "classical", "romantic", "impressionist", "contemporary"})
        vault = ConservatoryVaultService(PianoWalDatabase(self.db_path))
        active = vault.get_active_policy()
        self.assertEqual(active.version, 2)
        self.assertIn("temperature_by_period", active.payload)
        markdown = outcome.markdown_path.read_text(encoding="utf-8")
        self.assertIn("换版评估单", markdown)
        self.assertIn("CAL-ROMANTIC-ACCEPT-001", markdown)

    def test_frr_increase_blocks_publish_and_keeps_old_version(self) -> None:
        def sabotage_threshold(policy: dict) -> dict:
            policy["ood_free_energy_threshold"] = -30.0
            return policy

        outcome = run_release(
            dataset_path=self.dataset_path,
            out_dir=self.out_dir,
            db_path=self.db_path,
            reset_db=True,
            publish=True,
            http_check=False,
            n_boot=8,
            cv_folds=2,
            cv_repeats=2,
            candidate_mutator=sabotage_threshold,
        )
        self.assertEqual(outcome.decision, "REJECTED_FRR")
        self.assertFalse(outcome.report["gate"]["passed"])
        self.assertGreater(outcome.report["gate"]["frr_new"], 0.0)
        self.assertIsNone(outcome.report["switch"]["publish"])
        vault = ConservatoryVaultService(PianoWalDatabase(self.db_path))
        self.assertEqual(vault.get_active_policy().version, 1)
        markdown = outcome.markdown_path.read_text(encoding="utf-8")
        self.assertIn("拒绝发布", markdown)


if __name__ == "__main__":
    unittest.main()
