from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.calibration.resilience import CircuitBreaker, RetryPolicy
from hybrid_mcp_rl.calibration.sandbox import ReferenceSandbox
from hybrid_mcp_rl.common.executors import ExecutorHealth
from hybrid_mcp_rl.common.models import ToolCall, ToolResult, error_result
from hybrid_mcp_rl.envs.store import EpisodeStore


class FakeAdapter:
    name = "fake"
    version = "1"
    tools = ("create_refund",)

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def supports(self, call):
        return call.tool_name in self.tools

    def health(self):
        return ExecutorHealth(True, "fake available")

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
    adapter = FakeAdapter([RuntimeError("offline"), transient, success])
    sandbox = ReferenceSandbox(EpisodeStore(), adapter=adapter, retry_policy=RetryPolicy(max_attempts=3))

    result = sandbox.execute(call())

    assert result.ok
    assert adapter.calls == 3
    assert "sandbox:attempts:3" in result.provenance
    assert sandbox.circuit_breaker.failures == 0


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


def test_environment_accepts_replaceable_sandbox_adapter():
    adapter = FakeAdapter([success])
    env = HybridEnvironment(sandbox_adapter=adapter)
    result = env.call("create_refund", {"order_id": "ord-200", "reason": "adapter"}, "replaceable", "adapter-call")

    assert result.ok and result.executor_type == "sandbox"
    assert adapter.calls == 1
    assert env.capabilities()["executors"]["sandbox"]["version"] == "1"

