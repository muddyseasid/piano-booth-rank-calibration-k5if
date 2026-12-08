"""Contracts for SHA-256 hash-chained practice booth scheduling ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

GENESIS_HASH: str = "0" * 64


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable entry in the SHA-256 booth ranking ledger."""

    seq_id: int
    event_id: str
    event_type: str
    request_id: str
    config_hash: str
    prev_hash: str
    entry_hash: str
    payload: Mapping[str, Any]
    created_at: str


@dataclass(frozen=True)
class LedgerChainVerification:
    """Integrity audit report produced by walking the full ledger hash chain."""

    valid: bool
    total_entries: int
    head_hash: str
    broken_seq_id: int | None = None
    reason_code: str | None = None
    message: str = "ok"


@dataclass(frozen=True)
class LedgerCacheState:
    """In-memory ledger tail summary bound to active conservatory config_hash."""

    config_hash: str
    policy_version: int
    cached_head_hash: str
    cached_count: int
    stale: bool = False


@dataclass(frozen=True)
class LedgerExportResult:
    """Metadata describing an atomic JSON export of the ledger."""

    export_path: str
    total_entries: int
    head_hash: str
    chain_valid: bool
    config_hash: str
