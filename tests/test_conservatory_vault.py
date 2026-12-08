"""Unit tests for conservatory_vault subpackage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from piano_booth_rank.acoustics_ranker import AcousticsRankerService
from piano_booth_rank.booth_rank_ledger import BoothRankLedgerService
from piano_booth_rank.conservatory_vault import (
    ConservatoryVaultService,
    PolicyValidationError,
    StalePolicyVersionError,
)
from piano_booth_rank.piano_wal_db import PianoWalDatabase
from piano_booth_rank.tuner_window_rerank import TunerWindowRerankService


def _base_policy() -> dict:
    return {
        "policy_name": "conservatory-test",
        "temperature": 1.15,
        "ood_free_energy_threshold": -1.2,
        "min_domain_coverage": 0.35,
        "tone_window_size": 3,
        "max_same_maker_per_window": 1,
        "tuner_decay_half_life_hours": 72.0,
        "maker_target_ratios": {
            "steinway": 0.35,
            "bosendorfer": 0.25,
            "yamaha": 0.25,
            "fazioli": 0.15,
        },
        "maintenance_windows": [
            {"window_id": "TW-1", "booth_id": "BOOTH-A01", "start_min": 540, "end_min": 600}
        ],
    }


class TestConservatoryVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "vault.sqlite3"
        self.db = PianoWalDatabase(self.db_path)
        self.vault = ConservatoryVaultService(self.db, initial_policy=_base_policy())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_wal_journal_mode_is_enabled(self) -> None:
        with self.db.read_only() as conn:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")

    def test_stale_expected_version_is_rejected_without_mutating_state(self) -> None:
        v1 = self.vault.get_active_policy()
        updated = _base_policy()
        updated["temperature"] = 1.6
        self.vault.publish_policy(updated, expected_version=v1.version, author="admin_a")

        stale_payload = _base_policy()
        stale_payload["temperature"] = 2.9
        with self.assertRaises(StalePolicyVersionError) as err:
            self.vault.publish_policy(stale_payload, expected_version=1, author="admin_b")
        self.assertEqual(err.exception.expected_version, 1)
        self.assertEqual(err.exception.active_version, 2)

        current = self.vault.get_active_policy()
        self.assertEqual(current.version, 2)
        self.assertAlmostEqual(current.payload["temperature"], 1.6)

    def test_publish_broadcasts_config_hash_invalidation_to_three_downstream_modules(self) -> None:
        active = self.vault.get_active_policy()
        ranker = AcousticsRankerService(config_hash=active.config_hash, policy_version=active.version)
        reranker = TunerWindowRerankService(config_hash=active.config_hash, policy_version=active.version)
        ledger = BoothRankLedgerService(self.db, config_hash=active.config_hash, policy_version=active.version)

        self.vault.register_subscriber("acoustics_ranker", ranker)
        self.vault.register_subscriber("tuner_window_rerank", reranker)
        self.vault.register_subscriber("booth_rank_ledger", ledger)

        # Populate ledger summary cache before publish
        ledger.get_summary_cache()
        self.assertIsNotNone(ledger.summary_cache)

        new_pol = _base_policy()
        new_pol["tuner_decay_half_life_hours"] = 48.0
        new_pol["temperature"] = 1.45
        pub = self.vault.publish_policy(new_pol, expected_version=active.version, author="tuner_lead")

        sub_names = [r.subscriber_name for r in pub.invalidated_subscribers]
        self.assertEqual(
            sub_names,
            ["acoustics_ranker", "booth_rank_ledger", "tuner_window_rerank"],
        )
        self.assertEqual(ranker.config_hash, pub.snapshot.config_hash)
        self.assertEqual(reranker.config_hash, pub.snapshot.config_hash)
        self.assertEqual(ledger.config_hash, pub.snapshot.config_hash)
        self.assertAlmostEqual(reranker.half_life_hours, 48.0)
        self.assertIsNone(ledger.summary_cache)

    def test_rollback_creates_monotonic_version_and_updates_config_hash(self) -> None:
        v1 = self.vault.get_active_policy()
        pol2 = _base_policy()
        pol2["temperature"] = 1.9
        v2 = self.vault.publish_policy(pol2, expected_version=v1.version).snapshot

        rb = self.vault.rollback_policy(target_version=1, expected_version=v2.version, author="rollback_op")
        self.assertEqual(rb.snapshot.version, 3)
        self.assertEqual(rb.snapshot.rollback_from, 1)
        self.assertAlmostEqual(rb.snapshot.payload["temperature"], 1.15)
        self.assertNotEqual(rb.snapshot.config_hash, v2.config_hash)

    def test_rollback_rejects_stale_expected_version_and_missing_target(self) -> None:
        with self.assertRaises(StalePolicyVersionError):
            self.vault.rollback_policy(target_version=1, expected_version=99)
        with self.assertRaises(PolicyValidationError) as err:
            self.vault.rollback_policy(target_version=77, expected_version=1)
        self.assertEqual(err.exception.code, "UNKNOWN_TARGET_VERSION")

    def test_validates_invalid_window_bounds_and_negative_temperature(self) -> None:
        bad_temp = _base_policy()
        bad_temp["temperature"] = -0.5
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(bad_temp, expected_version=1)

        bad_win = _base_policy()
        bad_win["maintenance_windows"] = [
            {"window_id": "TW-BAD", "booth_id": "B1", "start_min": 650, "end_min": 600}
        ]
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(bad_win, expected_version=1)

    def test_list_versions_preserves_full_audit_history(self) -> None:
        pol2 = _base_policy()
        pol2["tone_window_size"] = 4
        self.vault.publish_policy(pol2, expected_version=1)
        versions = self.vault.list_versions()
        self.assertEqual([v.version for v in versions], [1, 2])
        self.assertEqual(versions[1].payload["tone_window_size"], 4)
        self.assertTrue(json.dumps(dict(versions[1].payload)))


if __name__ == "__main__":
    unittest.main()
