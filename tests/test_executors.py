from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.common.executors import HybridExecutor
from hybrid_mcp_rl.common.models import ToolCall


def test_all_executors_implement_uniform_contract_and_report_health():
    env = HybridEnvironment()

    assert set(env.executors) == {"program", "simulator", "sandbox"}
    for name, executor in env.executors.items():
        assert isinstance(executor, HybridExecutor)
        assert executor.capabilities().executor_type == name
        assert executor.health().healthy

    refund = ToolCall("create_refund", {"order_id": "ord-100", "reason": "test"}, "contract", "contract-1")
    assert not env.program.supports(refund)
    assert env.simulator.supports(refund) and env.simulator.preview(refund) is not None
    assert env.sandbox.supports(refund) and env.sandbox.preview(refund) is None


def test_environment_capabilities_are_versioned_and_serializable():
    capabilities = HybridEnvironment().capabilities()
    assert capabilities["environment_schema_version"] == 1
    assert capabilities["state_schema_version"] >= 3
    assert capabilities["executors"]["simulator"]["supports_preview"] is True

