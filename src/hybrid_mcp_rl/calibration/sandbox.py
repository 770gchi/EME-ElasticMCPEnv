"""Resilient sandbox executor wrapping a replaceable backend adapter."""

from __future__ import annotations

from hybrid_mcp_rl.common.executors import ExecutorCapabilities, ExecutorHealth
from hybrid_mcp_rl.common.models import ToolCall, ToolResult, error_result
from hybrid_mcp_rl.envs.store import EpisodeStore
from .adapters import LocalReferenceAdapter, SandboxAdapter
from .resilience import CircuitBreaker, RetryPolicy


class ReferenceSandbox:
    """Reference implementation intentionally does not import worldbook rules."""

    executor_type = "sandbox"

    def __init__(
        self,
        store: EpisodeStore,
        max_refund: float = 300.0,
        max_days: int = 30,
        *,
        adapter: SandboxAdapter | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.store = store
        self.adapter = adapter or LocalReferenceAdapter(store, max_refund=max_refund, max_days=max_days)
        self.retry_policy = retry_policy or RetryPolicy()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

    def supports(self, call: ToolCall) -> bool:
        return self.adapter.supports(call)

    def preview(self, call: ToolCall) -> ToolResult | None:
        return None

    def capabilities(self) -> ExecutorCapabilities:
        return ExecutorCapabilities("sandbox", self.adapter.version, self.adapter.tools, False, True, "reference")

    def health(self) -> ExecutorHealth:
        backend = self.adapter.health()
        if self.circuit_breaker.state == "open":
            return ExecutorHealth(False, f"Circuit open; backend={self.adapter.name}; {backend.detail}")
        return ExecutorHealth(backend.healthy, f"circuit={self.circuit_breaker.state}; backend={self.adapter.name}; {backend.detail}")

    def execute(self, call: ToolCall) -> ToolResult:
        if not self.circuit_breaker.allow_request():
            half_open = self.circuit_breaker.state == "half_open"
            code = "circuit_half_open" if half_open else "circuit_open"
            message = "Sandbox circuit breaker probe is already in flight" if half_open else "Sandbox circuit breaker is open"
            return error_result(call, "sandbox", code, message, provenance=[f"sandbox:{self.adapter.name}"])

        last_result: ToolResult | None = None
        last_exception: Exception | None = None
        attempts_made = 0
        retry_safe = bool(getattr(self.adapter, "is_retry_safe", lambda _: False)(call))
        for attempt in range(1, self.retry_policy.max_attempts + 1):
            attempts_made = attempt
            try:
                result = self.adapter.execute(call)
            except Exception as exc:  # adapter boundary intentionally normalizes backend failures
                last_exception = exc
                if retry_safe and self.retry_policy.is_retryable_exception(exc) and attempt < self.retry_policy.max_attempts:
                    continue
                break
            last_result = result
            code = result.error.get("code") if result.error else None
            if result.ok or code not in self.retry_policy.retryable_error_codes:
                self.circuit_breaker.record_success()
                if attempt > 1:
                    result.provenance.append(f"sandbox:attempts:{attempt}")
                return result
            if retry_safe and attempt < self.retry_policy.max_attempts:
                continue
            break

        self.circuit_breaker.record_failure()
        if last_result is not None:
            last_result.provenance.append(f"sandbox:attempts:{attempts_made}")
            return last_result
        message = f"Sandbox adapter unavailable after {attempts_made} attempts"
        if last_exception:
            message += f": {type(last_exception).__name__}"
        return error_result(call, "sandbox", "sandbox_unavailable", message, provenance=[f"sandbox:{self.adapter.name}"])

