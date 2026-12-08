"""SQLite WAL policy version control with optimistic locking and cache broadcast."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Mapping

from piano_booth_rank.pianist_ctx_prep.contracts import VALID_PERIODS
from piano_booth_rank.piano_wal_db import (
    PianoWalDatabase,
    compute_config_hash,
    utc_now_iso,
)

from .contracts import (
    CacheInvalidationProtocol,
    CacheInvalidationReceipt,
    PolicyPublishResult,
    PolicySnapshot,
    PolicyValidationError,
    StalePolicyVersionError,
)


class ConservatoryVaultService:
    """Manages versioned maker quotas and tuner windows via SQLite BEGIN IMMEDIATE."""

    def __init__(
        self,
        db: PianoWalDatabase,
        initial_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self.db = db
        self._subscribers: Dict[str, CacheInvalidationProtocol] = {}
        if initial_policy is not None:
            self.ensure_initialized(initial_policy)

    def register_subscriber(self, name: str, subscriber: CacheInvalidationProtocol) -> None:
        """Register a downstream cache subscriber and sync it with active policy if present."""
        self._subscribers[name] = subscriber
        active = self.get_active_policy_or_none()
        if active is not None:
            subscriber.invalidate_cache(
                new_config_hash=active.config_hash,
                policy_version=active.version,
                policy_payload=active.payload,
            )

    def ensure_initialized(self, initial_policy: Mapping[str, Any], author: str = "bootstrap") -> PolicySnapshot:
        """Seed version 1 inside BEGIN IMMEDIATE if the policy table is currently empty."""
        validated = self._validate_policy_payload(initial_policy)
        with self.db.begin_immediate() as conn:
            row = conn.execute(
                """
                SELECT pv.version, pv.policy_name, pv.config_hash, pv.payload_json,
                       pv.author, pv.rollback_from, pv.created_at
                FROM active_policy_pointer ap
                JOIN policy_versions pv ON ap.active_version = pv.version
                WHERE ap.id = 1
                """
            ).fetchone()
            if row is not None:
                return self._row_to_snapshot(row)

            version = 1
            now = utc_now_iso()
            canonical_payload = dict(validated)
            canonical_payload["policy_version"] = version
            config_hash = compute_config_hash(canonical_payload)
            payload_json = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True)
            conn.execute(
                """
                INSERT INTO policy_versions
                    (version, policy_name, config_hash, payload_json, author, rollback_from, created_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (version, str(canonical_payload["policy_name"]), config_hash, payload_json, author, now),
            )
            conn.execute(
                """
                INSERT INTO active_policy_pointer (id, active_version, config_hash, updated_at)
                VALUES (1, ?, ?, ?)
                """,
                (version, config_hash, now),
            )
            snapshot = PolicySnapshot(
                version=version,
                policy_name=str(canonical_payload["policy_name"]),
                config_hash=config_hash,
                payload=canonical_payload,
                author=author,
                created_at=now,
                rollback_from=None,
            )
        self._broadcast_invalidation(snapshot)
        return snapshot

    def get_active_policy_or_none(self) -> PolicySnapshot | None:
        with self.db.read_only() as conn:
            row = conn.execute(
                """
                SELECT pv.version, pv.policy_name, pv.config_hash, pv.payload_json,
                       pv.author, pv.rollback_from, pv.created_at
                FROM active_policy_pointer ap
                JOIN policy_versions pv ON ap.active_version = pv.version
                WHERE ap.id = 1
                """
            ).fetchone()
            return self._row_to_snapshot(row) if row is not None else None

    def get_active_policy(self) -> PolicySnapshot:
        """Fetch currently active conservatory policy snapshot."""
        snap = self.get_active_policy_or_none()
        if snap is None:
            raise PolicyValidationError("POLICY_NOT_INITIALIZED", "No active policy found in vault")
        return snap

    def list_versions(self) -> list[PolicySnapshot]:
        """List all persisted policy versions ordered chronologically."""
        with self.db.read_only() as conn:
            rows = conn.execute(
                """
                SELECT version, policy_name, config_hash, payload_json, author, rollback_from, created_at
                FROM policy_versions
                ORDER BY version ASC
                """
            ).fetchall()
            return [self._row_to_snapshot(r) for r in rows]

    def publish_policy(
        self,
        new_policy: Mapping[str, Any],
        *,
        expected_version: int,
        author: str = "conservatory_admin",
    ) -> PolicyPublishResult:
        """Publish a new policy version atomically if expected_version matches active_version."""
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 1:
            raise PolicyValidationError("INVALID_EXPECTED_VERSION", "expected_version must be an integer >= 1")
        validated = self._validate_policy_payload(new_policy)

        with self.db.begin_immediate() as conn:
            ptr = conn.execute(
                "SELECT active_version FROM active_policy_pointer WHERE id = 1"
            ).fetchone()
            if ptr is None:
                raise PolicyValidationError("POLICY_NOT_INITIALIZED", "Vault has not been initialized")
            active_version = int(ptr["active_version"])
            if active_version != expected_version:
                raise StalePolicyVersionError(expected_version=expected_version, active_version=active_version)

            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM policy_versions").fetchone()
            next_version = int(max_row["mv"]) + 1
            now = utc_now_iso()
            canonical_payload = dict(validated)
            canonical_payload["policy_version"] = next_version
            config_hash = compute_config_hash(canonical_payload)
            payload_json = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True)
            policy_name = str(canonical_payload["policy_name"])

            conn.execute(
                """
                INSERT INTO policy_versions
                    (version, policy_name, config_hash, payload_json, author, rollback_from, created_at)
                VALUES (?, ?, ?, ?, ?, NULL, ?)
                """,
                (next_version, policy_name, config_hash, payload_json, author, now),
            )
            conn.execute(
                """
                UPDATE active_policy_pointer
                SET active_version = ?, config_hash = ?, updated_at = ?
                WHERE id = 1
                """,
                (next_version, config_hash, now),
            )
            snapshot = PolicySnapshot(
                version=next_version,
                policy_name=policy_name,
                config_hash=config_hash,
                payload=canonical_payload,
                author=author,
                created_at=now,
                rollback_from=None,
            )

        receipts = self._broadcast_invalidation(snapshot)
        return PolicyPublishResult(snapshot=snapshot, invalidated_subscribers=receipts)

    def rollback_policy(
        self,
        *,
        target_version: int,
        expected_version: int,
        author: str = "conservatory_admin",
    ) -> PolicyPublishResult:
        """Create a new monotonic version restoring target_version after optimistic lock check."""
        if isinstance(target_version, bool) or not isinstance(target_version, int) or target_version < 1:
            raise PolicyValidationError("INVALID_TARGET_VERSION", "target_version must be an integer >= 1")
        if isinstance(expected_version, bool) or not isinstance(expected_version, int) or expected_version < 1:
            raise PolicyValidationError("INVALID_EXPECTED_VERSION", "expected_version must be an integer >= 1")

        with self.db.begin_immediate() as conn:
            ptr = conn.execute(
                "SELECT active_version FROM active_policy_pointer WHERE id = 1"
            ).fetchone()
            if ptr is None:
                raise PolicyValidationError("POLICY_NOT_INITIALIZED", "Vault has not been initialized")
            active_version = int(ptr["active_version"])
            if active_version != expected_version:
                raise StalePolicyVersionError(expected_version=expected_version, active_version=active_version)

            target_row = conn.execute(
                "SELECT version, policy_name, payload_json FROM policy_versions WHERE version = ?",
                (target_version,),
            ).fetchone()
            if target_row is None:
                raise PolicyValidationError("UNKNOWN_TARGET_VERSION", f"Version {target_version} does not exist")

            max_row = conn.execute("SELECT COALESCE(MAX(version), 0) AS mv FROM policy_versions").fetchone()
            next_version = int(max_row["mv"]) + 1
            now = utc_now_iso()
            restored_payload = json.loads(target_row["payload_json"])
            restored_payload["policy_version"] = next_version
            config_hash = compute_config_hash(restored_payload)
            payload_json = json.dumps(restored_payload, ensure_ascii=False, sort_keys=True)
            policy_name = str(restored_payload.get("policy_name", target_row["policy_name"]))

            conn.execute(
                """
                INSERT INTO policy_versions
                    (version, policy_name, config_hash, payload_json, author, rollback_from, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (next_version, policy_name, config_hash, payload_json, author, target_version, now),
            )
            conn.execute(
                """
                UPDATE active_policy_pointer
                SET active_version = ?, config_hash = ?, updated_at = ?
                WHERE id = 1
                """,
                (next_version, config_hash, now),
            )
            snapshot = PolicySnapshot(
                version=next_version,
                policy_name=policy_name,
                config_hash=config_hash,
                payload=restored_payload,
                author=author,
                created_at=now,
                rollback_from=target_version,
            )

        receipts = self._broadcast_invalidation(snapshot)
        return PolicyPublishResult(snapshot=snapshot, invalidated_subscribers=receipts)

    def _broadcast_invalidation(self, snapshot: PolicySnapshot) -> tuple[CacheInvalidationReceipt, ...]:
        receipts: list[CacheInvalidationReceipt] = []
        for sub_name in sorted(self._subscribers.keys()):
            sub = self._subscribers[sub_name]
            sub.invalidate_cache(
                new_config_hash=snapshot.config_hash,
                policy_version=snapshot.version,
                policy_payload=snapshot.payload,
            )
            receipts.append(
                CacheInvalidationReceipt(
                    subscriber_name=sub_name,
                    new_config_hash=snapshot.config_hash,
                    policy_version=snapshot.version,
                )
            )
        return tuple(receipts)

    @staticmethod
    def _validate_policy_payload(raw: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(raw, Mapping):
            raise PolicyValidationError("INVALID_POLICY", "Policy payload must be a JSON object")
        policy_name = str(raw.get("policy_name", "")).strip()
        if not policy_name:
            raise PolicyValidationError("MISSING_POLICY_NAME", "policy_name is required")
        temperature = float(raw.get("temperature", 1.15))
        if temperature <= 0.0:
            raise PolicyValidationError("INVALID_TEMPERATURE", "temperature must be > 0")
        period_temperatures = ConservatoryVaultService._validate_period_temperatures(
            raw.get("temperature_by_period")
        )
        ood_threshold = float(raw.get("ood_free_energy_threshold", -1.2))
        min_cov = float(raw.get("min_domain_coverage", 0.35))
        if not (0.0 <= min_cov <= 1.0):
            raise PolicyValidationError("INVALID_DOMAIN_COVERAGE", "min_domain_coverage must be in [0, 1]")
        window_size = int(raw.get("tone_window_size", 3))
        if window_size < 2:
            raise PolicyValidationError("INVALID_WINDOW_SIZE", "tone_window_size must be >= 2")
        max_same = int(raw.get("max_same_maker_per_window", 1))
        if max_same < 1:
            raise PolicyValidationError("INVALID_MAX_SAME_MAKER", "max_same_maker_per_window must be >= 1")
        half_life = float(raw.get("tuner_decay_half_life_hours", 72.0))
        if half_life <= 0.0:
            raise PolicyValidationError("INVALID_HALF_LIFE", "tuner_decay_half_life_hours must be > 0")

        ratios_raw = raw.get("maker_target_ratios")
        if not isinstance(ratios_raw, Mapping) or not ratios_raw:
            raise PolicyValidationError("INVALID_MAKER_RATIOS", "maker_target_ratios must be a non-empty object")
        ratios = {str(k).lower(): float(v) for k, v in ratios_raw.items()}
        if any(v < 0.0 for v in ratios.values()) or sum(ratios.values()) <= 0.0:
            raise PolicyValidationError("INVALID_MAKER_RATIOS", "maker_target_ratios values must be >= 0 with positive sum")

        windows_raw = raw.get("maintenance_windows", [])
        if not isinstance(windows_raw, list):
            raise PolicyValidationError("INVALID_WINDOWS", "maintenance_windows must be a list")
        clean_windows: list[dict[str, Any]] = []
        for item in windows_raw:
            if not isinstance(item, Mapping):
                raise PolicyValidationError("INVALID_WINDOW_ITEM", "Each maintenance window must be an object")
            start_min = int(item["start_min"])
            end_min = int(item["end_min"])
            if start_min < 0 or end_min > 1440 or start_min >= end_min:
                raise PolicyValidationError(
                    "INVALID_WINDOW_BOUNDS",
                    f"Window {item.get('window_id')} must satisfy 0 <= start_min < end_min <= 1440",
                )
            clean_windows.append(
                {
                    "window_id": str(item["window_id"]),
                    "booth_id": str(item["booth_id"]),
                    "start_min": start_min,
                    "end_min": end_min,
                    "technician": str(item.get("technician", "staff_tuner")),
                    "task": str(item.get("task", "voicing")),
                }
            )

        payload = {
            "policy_name": policy_name,
            "temperature": temperature,
            "ood_free_energy_threshold": ood_threshold,
            "min_domain_coverage": min_cov,
            "tone_window_size": window_size,
            "max_same_maker_per_window": max_same,
            "tuner_decay_half_life_hours": half_life,
            "maker_target_ratios": ratios,
            "maintenance_windows": clean_windows,
        }
        if period_temperatures is not None:
            payload["temperature_by_period"] = period_temperatures
        return payload

    @staticmethod
    def _validate_period_temperatures(raw: Any) -> dict[str, float] | None:
        """Validate the optional era-grouped temperature map.

        ``None``/absent means the policy uses the single global ``temperature``.
        Every key must be a known repertoire period and every value a finite T in
        the same safe range enforced by the ranker (>= 0.05).
        """
        if raw is None:
            return None
        if not isinstance(raw, Mapping) or not raw:
            raise PolicyValidationError(
                "INVALID_TEMPERATURE_BY_PERIOD",
                "temperature_by_period must be a non-empty object keyed by repertoire period",
            )
        cleaned: dict[str, float] = {}
        for raw_period, raw_temp in raw.items():
            period = str(raw_period).strip().lower()
            if period not in VALID_PERIODS:
                raise PolicyValidationError(
                    "INVALID_TEMPERATURE_BY_PERIOD",
                    f"Unknown repertoire period '{raw_period}'. Valid: {sorted(VALID_PERIODS)}",
                )
            try:
                temp = float(raw_temp)
            except (TypeError, ValueError) as exc:
                raise PolicyValidationError(
                    "INVALID_TEMPERATURE_BY_PERIOD",
                    f"Temperature for period '{period}' must be numeric, got {raw_temp!r}",
                ) from exc
            if not math.isfinite(temp) or temp <= 0.05 or temp > 10.0:
                raise PolicyValidationError(
                    "INVALID_TEMPERATURE_BY_PERIOD",
                    f"Temperature for period '{period}' must be finite in (0.05, 10.0], got {temp}",
                )
            cleaned[period] = round(temp, 4)
        return cleaned

    @staticmethod
    def _row_to_snapshot(row: Any) -> PolicySnapshot:
        return PolicySnapshot(
            version=int(row["version"]),
            policy_name=str(row["policy_name"]),
            config_hash=str(row["config_hash"]),
            payload=json.loads(row["payload_json"]),
            author=str(row["author"]),
            created_at=str(row["created_at"]),
            rollback_from=int(row["rollback_from"]) if row["rollback_from"] is not None else None,
        )
