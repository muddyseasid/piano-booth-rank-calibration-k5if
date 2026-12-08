"""SHA-256 hash-chained booth scheduling ledger with config-bound cache and atomic export."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Mapping

from piano_booth_rank.piano_wal_db import (
    PianoWalDatabase,
    atomic_write_json,
    compute_config_hash,
    utc_now_iso,
)

from .contracts import (
    GENESIS_HASH,
    LedgerCacheState,
    LedgerChainVerification,
    LedgerEntry,
    LedgerExportResult,
)


class BoothRankLedgerService:
    """Appends, verifies, and atomically exports SHA-256 hash-chained ranking records."""

    def __init__(self, db: PianoWalDatabase, config_hash: str = "bootstrap", policy_version: int = 1) -> None:
        self.db = db
        self._config_hash = config_hash
        self._policy_version = policy_version
        self._summary_cache: LedgerCacheState | None = None
        self.invalidation_count = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def summary_cache(self) -> LedgerCacheState | None:
        return self._summary_cache

    def invalidate_cache(
        self,
        *,
        new_config_hash: str,
        policy_version: int,
        policy_payload: Mapping[str, Any] | None = None,
    ) -> None:
        """Invalidate cached chain-head summary when conservatory_vault rotates config_hash."""
        del policy_payload
        self._config_hash = new_config_hash
        self._policy_version = policy_version
        self._summary_cache = None
        self.invalidation_count += 1

    def append_event(
        self,
        *,
        event_type: str,
        request_id: str,
        payload: Mapping[str, Any],
        config_hash: str | None = None,
        event_id: str | None = None,
    ) -> LedgerEntry:
        """Append a tamper-evident SHA-256 hash-chained event inside BEGIN IMMEDIATE."""
        active_hash = config_hash or self._config_hash
        evt_id = event_id or f"EVT-{uuid.uuid4().hex[:12]}"
        created_at = utc_now_iso()
        clean_payload = json.loads(json.dumps(dict(payload), ensure_ascii=False))

        with self.db.begin_immediate() as conn:
            tail = conn.execute(
                "SELECT entry_hash FROM booth_ledger_entries ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(tail["entry_hash"]) if tail is not None else GENESIS_HASH

            digest_input = {
                "event_id": evt_id,
                "event_type": event_type,
                "request_id": request_id,
                "config_hash": active_hash,
                "prev_hash": prev_hash,
                "payload": clean_payload,
                "created_at": created_at,
            }
            entry_hash = compute_config_hash(digest_input)
            payload_json = json.dumps(clean_payload, ensure_ascii=False, sort_keys=True)

            cursor = conn.execute(
                """
                INSERT INTO booth_ledger_entries
                    (event_id, event_type, request_id, config_hash, prev_hash, entry_hash, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (evt_id, event_type, request_id, active_hash, prev_hash, entry_hash, payload_json, created_at),
            )
            seq_id = int(cursor.lastrowid)

        self._summary_cache = None
        return LedgerEntry(
            seq_id=seq_id,
            event_id=evt_id,
            event_type=event_type,
            request_id=request_id,
            config_hash=active_hash,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            payload=clean_payload,
            created_at=created_at,
        )

    def list_entries(self, limit: int = 200) -> list[LedgerEntry]:
        """Return ledger entries in chronological sequence order."""
        with self.db.read_only() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, event_id, event_type, request_id, config_hash,
                       prev_hash, entry_hash, payload_json, created_at
                FROM booth_ledger_entries
                ORDER BY seq_id ASC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            return [self._row_to_entry(r) for r in rows]

    def get_summary_cache(self) -> LedgerCacheState:
        """Return or populate config-hash bound summary cache of ledger state."""
        if self._summary_cache is not None and self._summary_cache.config_hash == self._config_hash:
            return self._summary_cache
        verification = self.verify_chain()
        state = LedgerCacheState(
            config_hash=self._config_hash,
            policy_version=self._policy_version,
            cached_head_hash=verification.head_hash,
            cached_count=verification.total_entries,
            stale=False,
        )
        self._summary_cache = state
        return state

    def verify_chain(self) -> LedgerChainVerification:
        """Verify every link and SHA-256 entry hash from genesis through the latest entry."""
        with self.db.read_only() as conn:
            rows = conn.execute(
                """
                SELECT seq_id, event_id, event_type, request_id, config_hash,
                       prev_hash, entry_hash, payload_json, created_at
                FROM booth_ledger_entries
                ORDER BY seq_id ASC
                """
            ).fetchall()

        expected_prev = GENESIS_HASH
        for row in rows:
            seq_id = int(row["seq_id"])
            actual_prev = str(row["prev_hash"])
            if actual_prev != expected_prev:
                return LedgerChainVerification(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_prev,
                    broken_seq_id=seq_id,
                    reason_code="LEDGER_CHAIN_TAMPERED",
                    message=f"prev_hash mismatch at seq_id={seq_id}",
                )

            payload_obj = json.loads(row["payload_json"])
            expected_entry_hash = compute_config_hash(
                {
                    "event_id": str(row["event_id"]),
                    "event_type": str(row["event_type"]),
                    "request_id": str(row["request_id"]),
                    "config_hash": str(row["config_hash"]),
                    "prev_hash": actual_prev,
                    "payload": payload_obj,
                    "created_at": str(row["created_at"]),
                }
            )
            actual_entry_hash = str(row["entry_hash"])
            if actual_entry_hash != expected_entry_hash:
                return LedgerChainVerification(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=actual_prev,
                    broken_seq_id=seq_id,
                    reason_code="LEDGER_CHAIN_TAMPERED",
                    message=f"entry_hash mismatch at seq_id={seq_id}",
                )
            expected_prev = actual_entry_hash

        return LedgerChainVerification(
            valid=True,
            total_entries=len(rows),
            head_hash=expected_prev,
            broken_seq_id=None,
            reason_code=None,
            message="ok",
        )

    def export_atomic_json(self, output_path: str | Path) -> LedgerExportResult:
        """Export full ledger and chain verification report atomically via fsync + os.replace."""
        entries = self.list_entries(limit=100000)
        verification = self.verify_chain()
        document = {
            "config_hash": self._config_hash,
            "policy_version": self._policy_version,
            "verification": {
                "valid": verification.valid,
                "total_entries": verification.total_entries,
                "head_hash": verification.head_hash,
                "broken_seq_id": verification.broken_seq_id,
                "reason_code": verification.reason_code,
                "message": verification.message,
            },
            "entries": [
                {
                    "seq_id": e.seq_id,
                    "event_id": e.event_id,
                    "event_type": e.event_type,
                    "request_id": e.request_id,
                    "config_hash": e.config_hash,
                    "prev_hash": e.prev_hash,
                    "entry_hash": e.entry_hash,
                    "payload": dict(e.payload),
                    "created_at": e.created_at,
                }
                for e in entries
            ],
        }
        dest = atomic_write_json(output_path, document)
        return LedgerExportResult(
            export_path=str(dest),
            total_entries=len(entries),
            head_hash=verification.head_hash,
            chain_valid=verification.valid,
            config_hash=self._config_hash,
        )

    @staticmethod
    def _row_to_entry(row: Any) -> LedgerEntry:
        return LedgerEntry(
            seq_id=int(row["seq_id"]),
            event_id=str(row["event_id"]),
            event_type=str(row["event_type"]),
            request_id=str(row["request_id"]),
            config_hash=str(row["config_hash"]),
            prev_hash=str(row["prev_hash"]),
            entry_hash=str(row["entry_hash"]),
            payload=json.loads(row["payload_json"]),
            created_at=str(row["created_at"]),
        )
