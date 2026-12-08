"""SQLite WAL persistence, canonical hashing, and atomic file primitives."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def canonical_json(payload: Any) -> str:
    """Serialize any JSON-compatible object deterministically."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_config_hash(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def atomic_write_json(target_path: str | Path, payload: Any) -> Path:
    """Atomically write JSON to disk using temporary file, fsync, and os.replace."""
    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
        dir_fd = os.open(str(dest.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return dest


class PianoWalDatabase:
    """Thread-safe SQLite WAL database wrapper supporting BEGIN IMMEDIATE transactions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured for WAL mode and explicit transactions."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def begin_immediate(self) -> Iterator[sqlite3.Connection]:
        """Acquire an exclusive SQLite write lock up front via BEGIN IMMEDIATE."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def read_only(self) -> Iterator[sqlite3.Connection]:
        """Open a connection for read queries and close cleanly."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        statements = (
            """
            CREATE TABLE IF NOT EXISTS policy_versions (
                version INTEGER PRIMARY KEY,
                policy_name TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                author TEXT NOT NULL,
                rollback_from INTEGER,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS active_policy_pointer (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                active_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (active_version) REFERENCES policy_versions(version)
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS booth_ledger_entries (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                event_type TEXT NOT NULL,
                request_id TEXT NOT NULL,
                config_hash TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_ledger_request_id ON booth_ledger_entries(request_id)",
            "CREATE INDEX IF NOT EXISTS idx_ledger_config_hash ON booth_ledger_entries(config_hash)",
        )
        with self.begin_immediate() as conn:
            for stmt in statements:
                conn.execute(stmt)
