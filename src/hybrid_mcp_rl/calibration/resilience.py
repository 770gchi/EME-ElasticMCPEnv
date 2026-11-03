"""Deterministic retry and circuit-breaker primitives for sandbox adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Callable, Literal


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 2
    retryable_error_codes: frozenset[str] = frozenset({"timeout", "transient_error", "sandbox_unavailable"})

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")


@dataclass(slots=True)
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_timeout: float = 30.0
    clock: Callable[[], float] = monotonic
    failures: int = 0
    opened_at: float | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)

    @property
    def state(self) -> Literal["closed", "open", "half_open"]:
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.recovery_timeout:
            return "half_open"
        return "open"

    def allow_request(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.opened_at = self.clock()

