from concurrent.futures import ThreadPoolExecutor

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.calibration.resilience import CircuitBreaker, RetryPolicy, TransientSandboxError
from hybrid_mcp_rl.calibration.sandbox import ReferenceSandbox
from hybrid_mcp_rl.common.executors import ExecutorHealth
from hybrid_mcp_rl.common.models import ToolCall, ToolResult, error_result
from hybrid_mcp_rl.envs.store import EpisodeStore


class FakeAdapter:
    name = "fake"
    version = "1"
    tools = ("create_refund",)

    def __init__(self, outcomes, *, retry_safe=False):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.retry_safe = retry_safe

    def supports(self, call):
        return call.tool_name in self.tools

    def health(self):
        return ExecutorHealth(True, "fake available")

    def is_retry_safe(self, call):
        return self.retry_safe and call.call_id is not None

    def execute(self, call):
        self.calls += 1
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome(call) if callable(outcome) else outcome


def success(call):
    return ToolResult(True, call.tool_name, call.episode_id, "sandbox", data={"status": "approved"}, call_id=call.call_id)


def transient(call):
    return error_result(call, "sandbox", "transient_error", "retry me")


def policy_denial(call):
    return error_result(call, "sandbox", "refund_window_expired", "do not retry")


def call():
    return ToolCall("create_refund", {"order_id": "ord-200", "reason": "test"}, "resilience", "call-1")


def test_retry_recovers_from_adapter_exception_and_transient_result():
    adapter = FakeAdapter([TransientSandboxError("offline"), transient, success], retry_safe=True)
    sandbox = ReferenceSandbox(EpisodeStore(), adapter=adapter, retry_policy=RetryPolicy(max_attempts=3))

    result = sandbox.execute(call())

    assert result.ok
    assert adapter.calls == 3
    assert "sandbox:attempts:3" in result.provenance
    assert sandbox.circuit_breaker.failures == 0


def test_unknown_exception_and_unsafe_mutation_are_never_retried():
    unknown = FakeAdapter([RuntimeError("bug"), success], retry_safe=True)
    unknown_result = ReferenceSandbox(EpisodeStore(), adapter=unknown, retry_policy=RetryPolicy(max_attempts=3)).execute(call())
    assert not unknown_result.ok and unknown.calls == 1

    unsafe = FakeAdapter([transient, success])
    unsafe_result = ReferenceSandbox(EpisodeStore(), adapter=unsafe, retry_policy=RetryPolicy(max_attempts=3)).execute(call())
    assert not unsafe_result.ok and unsafe.calls == 1
    assert "sandbox:attempts:1" in unsafe_result.provenance


def test_business_policy_denial_is_never_retried():
    adapter = FakeAdapter([policy_denial])
    sandbox = ReferenceSandbox(EpisodeStore(), adapter=adapter, retry_policy=RetryPolicy(max_attempts=5))

    result = sandbox.execute(call())

    assert not result.ok and result.error["code"] == "refund_window_expired"
    assert adapter.calls == 1
    assert sandbox.circuit_breaker.failures == 0


def test_circuit_opens_and_half_open_success_recovers():
    now = [100.0]
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=10, clock=lambda: now[0])
    adapter = FakeAdapter([RuntimeError("offline")])
    sandbox = ReferenceSandbox(EpisodeStore(), adapter=adapter, retry_policy=RetryPolicy(max_attempts=1), circuit_breaker=breaker)

    assert sandbox.execute(call()).error["code"] == "sandbox_unavailable"
    assert sandbox.execute(call()).error["code"] == "sandbox_unavailable"
    assert breaker.state == "open"
    assert sandbox.execute(call()).error["code"] == "circuit_open"
    assert adapter.calls == 2

    now[0] += 11
    adapter.outcomes = [success]
    recovered = sandbox.execute(call())
    assert recovered.ok
    assert breaker.state == "closed"
    assert sandbox.health().healthy


def test_half_open_allows_exactly_one_concurrent_probe():
    now = [100.0]
    breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=10, clock=lambda: now[0])
    breaker.record_failure()
    now[0] += 11

    with ThreadPoolExecutor(max_workers=8) as pool:
        decisions = list(pool.map(lambda _: breaker.allow_request(), range(8)))

    assert decisions.count(True) == 1
    assert decisions.count(False) == 7
    breaker.record_failure()
    assert breaker.state == "open"


def test_environment_accepts_replaceable_sandbox_adapter():
    adapter = FakeAdapter([success])
    env = HybridEnvironment(sandbox_adapter=adapter)
    result = env.call("create_refund", {"order_id": "ord-200", "reason": "adapter"}, "replaceable", "adapter-call")

    assert result.ok and result.executor_type == "sandbox"
    assert adapter.calls == 1
    assert env.capabilities()["executors"]["sandbox"]["version"] == "1"

