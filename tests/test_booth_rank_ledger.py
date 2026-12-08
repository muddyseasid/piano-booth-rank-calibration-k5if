"""Unit tests for booth_rank_ledger subpackage."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from piano_booth_rank.booth_rank_ledger import BoothRankLedgerService, GENESIS_HASH
from piano_booth_rank.piano_wal_db import PianoWalDatabase


class TestBoothRankLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "ledger.sqlite3"
        self.db = PianoWalDatabase(self.db_path)
        self.ledger = BoothRankLedgerService(self.db, config_hash="hash-v1", policy_version=1)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_hash_chain_links_entries_from_genesis(self) -> None:
        e1 = self.ledger.append_event(
            event_type="BOOTH_RANKED",
            request_id="REQ-1",
            payload={"top_booth": "BOOTH-A01"},
        )
        e2 = self.ledger.append_event(
            event_type="BOOTH_RANKED",
            request_id="REQ-2",
            payload={"top_booth": "BOOTH-D01"},
        )
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 2)
        self.assertEqual(ver.head_hash, e2.entry_hash)

    def test_verify_chain_detects_payload_tampering(self) -> None:
        self.ledger.append_event(event_type="BOOTH_RANKED", request_id="REQ-1", payload={"top": "A01"})
        self.ledger.append_event(event_type="BOOTH_RANKED", request_id="REQ-2", payload={"top": "B01"})

        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE booth_ledger_entries SET payload_json = ? WHERE seq_id = 1",
                ('{"top":"TAMPERED"}',),
            )

        ver = self.ledger.verify_chain()
        self.assertFalse(ver.valid)
        self.assertEqual(ver.broken_seq_id, 1)
        self.assertEqual(ver.reason_code, "LEDGER_CHAIN_TAMPERED")

    def test_verify_chain_detects_broken_prev_hash_link(self) -> None:
        self.ledger.append_event(event_type="BOOTH_RANKED", request_id="REQ-1", payload={"top": "A01"})
        self.ledger.append_event(event_type="BOOTH_RANKED", request_id="REQ-2", payload={"top": "B01"})

        with self.db.begin_immediate() as conn:
            conn.execute(
                "UPDATE booth_ledger_entries SET prev_hash = ? WHERE seq_id = 2",
                ("f" * 64,),
            )

        ver = self.ledger.verify_chain()
        self.assertFalse(ver.valid)
        self.assertEqual(ver.broken_seq_id, 2)
        self.assertEqual(ver.reason_code, "LEDGER_CHAIN_TAMPERED")

    def test_config_hash_invalidation_clears_summary_cache(self) -> None:
        self.ledger.append_event(event_type="BOOTH_RANKED", request_id="REQ-1", payload={"top": "A01"})
        cached = self.ledger.get_summary_cache()
        self.assertEqual(cached.config_hash, "hash-v1")
        self.assertEqual(cached.cached_count, 1)

        self.ledger.invalidate_cache(new_config_hash="hash-v2", policy_version=2)
        self.assertIsNone(self.ledger.summary_cache)
        refreshed = self.ledger.get_summary_cache()
        self.assertEqual(refreshed.config_hash, "hash-v2")
        self.assertEqual(refreshed.policy_version, 2)

    def test_atomic_json_export_writes_valid_verified_document(self) -> None:
        self.ledger.append_event(event_type="OOD_REJECTED", request_id="REQ-OOD", payload={"reason": "noise"})
        export_path = Path(self.tmp.name) / "exports" / "ledger.json"
        res = self.ledger.export_atomic_json(export_path)
        self.assertTrue(export_path.is_file())
        self.assertTrue(res.chain_valid)
        self.assertEqual(res.total_entries, 1)

        loaded = json.loads(export_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["config_hash"], "hash-v1")
        self.assertTrue(loaded["verification"]["valid"])
        self.assertEqual(len(loaded["entries"]), 1)

    def test_atomic_export_leaves_no_temp_files_behind(self) -> None:
        export_dir = Path(self.tmp.name) / "clean_export"
        export_path = export_dir / "ledger.json"
        self.ledger.append_event(event_type="BOOTH_RANKED", request_id="REQ-C", payload={"ok": True})
        self.ledger.export_atomic_json(export_path)
        names = [p.name for p in export_dir.iterdir()]
        self.assertEqual(names, ["ledger.json"])

    def test_empty_ledger_verifies_valid_with_genesis_head(self) -> None:
        ver = self.ledger.verify_chain()
        self.assertTrue(ver.valid)
        self.assertEqual(ver.total_entries, 0)
        self.assertEqual(ver.head_hash, GENESIS_HASH)


if __name__ == "__main__":
    unittest.main()
