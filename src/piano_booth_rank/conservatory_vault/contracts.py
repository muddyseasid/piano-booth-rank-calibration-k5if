"""Contracts for SQLite WAL policy versioning, optimistic locking, and cache invalidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Tuple


class PolicyValidationError(ValueError):
    """Raised when a policy payload fails domain or schema validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class StalePolicyVersionError(RuntimeError):
    """Raised when an optimistic-locked publish or rollback sees a stale expected_version."""

    def __init__(self, expected_version: int, active_version: int) -> None:
        super().__init__(
            f"Stale policy version: expected={expected_version}, active={active_version}"
        )
        self.code = "STALE_POLICY_VERSION"
        self.expected_version = expected_version
        self.active_version = active_version


class CacheInvalidationProtocol(Protocol):
    """Protocol implemented by downstream caches subscribing to config_hash updates."""

    def invalidate_cache(
        self,
        *,
        new_config_hash: str,
        policy_version: int,
        policy_payload: Mapping[str, Any] | None = None,
    ) -> None:
        ...


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable persisted version of conservatory ranking and tuning policy."""

    version: int
    policy_name: str
    config_hash: str
    payload: Mapping[str, Any]
    author: str
    created_at: str
    rollback_from: int | None = None


@dataclass(frozen=True)
class CacheInvalidationReceipt:
    """Acknowledgement emitted when a downstream module invalidates its config_hash cache."""

    subscriber_name: str
    new_config_hash: str
    policy_version: int


@dataclass(frozen=True)
class PolicyPublishResult:
    """Result returned by publish or rollback along with cache invalidation receipts."""

    snapshot: PolicySnapshot
    invalidated_subscribers: Tuple[CacheInvalidationReceipt, ...]
