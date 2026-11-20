"""Deterministic retry and circuit-breaker primitives for sandbox adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Callable, Literal


class SandboxAdapterError(RuntimeError):
    """Typed adapter failure; unknown exceptions are never retryable."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class TransientSandboxError(SandboxAdapterError):
    """A transport/backend failure that may be retried when the call is idempotent."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=True)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 2
    retryable_error_codes: frozenset[str] = frozenset({"timeout", "transient_error", "sandbox_unavailable"})

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    @staticmethod
    def is_retryable_exception(exc: Exception) -> bool:
        return isinstance(exc, SandboxAdapterError) and exc.retryable


@dataclass(slots=True)
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_timeout: float = 30.0
    clock: Callable[[], float] = monotonic
    failures: int = 0
    opened_at: float | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)
    _half_open_probe_in_flight: bool = field(default=False, init=False, repr=False)

    def _state_unlocked(self) -> Literal["closed", "open", "half_open"]:
        if self.opened_at is None:
            return "closed"
        if self.clock() - self.opened_at >= self.recovery_timeout:
            return "half_open"
        return "open"

    @property
    def state(self) -> Literal["closed", "open", "half_open"]:
        with self._lock:
            return self._state_unlocked()

    def allow_request(self) -> bool:
        with self._lock:
            state = self._state_unlocked()
            if state == "open":
                return False
            if state == "half_open":
                if self._half_open_probe_in_flight:
                    return False
                self._half_open_probe_in_flight = True
            return True

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None
            self._half_open_probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self._half_open_probe_in_flight or self.failures >= self.failure_threshold:
                self.opened_at = self.clock()
            self._half_open_probe_in_flight = False

