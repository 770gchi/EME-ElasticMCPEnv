from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.calibration.diff import has_diff, transition_diff
from hybrid_mcp_rl.calibration.logger import CalibrationLogger
from hybrid_mcp_rl.calibration.models import CALIBRATION_SCHEMA_VERSION, CalibrationVersions
from hybrid_mcp_rl.common.models import ToolCall, ToolResult


def test_versioned_record_classifies_overbroad_rule_and_transition_gap():
    env = HybridEnvironment()
    env.call("create_refund", {"order_id": "ord-300", "reason": "late"}, "classified", "classified-1")
    record = env.calibration.records[0]

    assert record["schema_version"] == CALIBRATION_SCHEMA_VERSION
    assert record["record_id"].startswith("cal-")
    assert {"outcome_mismatch", "overbroad_rule", "wrong_precondition", "wrong_state_effect"} <= set(record["classifications"])
    assert record["transition_diff"]["missing_from_sandbox"]
    assert record["versions"]["router"] == "1:risk_calibration_aware"
    assert record["versions"]["state_schema"] >= 3
    assert record["versions"]["worldbook"].startswith("1:")
    assert record["versions"]["sandbox_adapter"] == "local_reference"


def test_uncovered_high_value_refund_is_classified_as_missing_rule():
    env = HybridEnvironment()
    env.call("create_refund", {"order_id": "ord-200", "reason": "high value"}, "missing", "missing-1")
    record = env.calibration.records[0]

    assert record["simulator_candidate"] is None
    assert record["classifications"] == ["missing_rule"]
    assert record["is_mismatch"] is True


def test_semantic_transition_diff_ignores_executor_and_version_metadata():
    candidate_transition = {
        "entity_type": "order",
        "entity_id": "ord-1",
        "operation": "update",
        "before": {"status": "delivered", "version": 0},
        "after": {"status": "refunded", "version": 1, "executor_type": "simulator"},
    }
    sandbox_transition = {
        **candidate_transition,
        "after": {"status": "refunded", "version": 9, "executor_type": "sandbox"},
    }
    candidate = ToolResult(True, "create_refund", "ep", "simulator", transitions=[candidate_transition])
    sandbox = ToolResult(True, "create_refund", "ep", "sandbox", transitions=[sandbox_transition])

    assert not has_diff(transition_diff(candidate, sandbox))


def test_response_contract_diff_and_aggregation_are_actionable():
    logger = CalibrationLogger()
    versions = CalibrationVersions(1, 3, "router-1", "worldbook-1", "adapter", "1")
    call = ToolCall("create_refund", {"order_id": "ord-1"}, "aggregate", "aggregate-1")
    candidate = ToolResult(True, call.tool_name, call.episode_id, "simulator", data={"status": "approved", "amount": 10})
    sandbox = ToolResult(True, call.tool_name, call.episode_id, "sandbox", data={"status": "manual_review", "ticket": "t1"})

    record = logger.compare(call, candidate, sandbox, versions=versions)
    summary = logger.summary()

    assert "response_contract_mismatch" in record["classifications"]
    assert record["response_diff"]["changed"]["status"] == {"simulator": "approved", "sandbox": "manual_review"}
    assert record["response_diff"]["missing_from_sandbox"] == {"amount": 10}
    assert record["response_diff"]["unexpected_from_sandbox"] == {"ticket": "t1"}
    assert summary["classification_counts"]["response_contract_mismatch"] == 1
    assert summary["worldbook_counts"] == {"worldbook-1": 1}


def test_calibration_record_id_is_stable_for_same_lineage():
    versions = CalibrationVersions(1, 3, "r1", "w1", "a1", "1")
    call = ToolCall("create_refund", {"order_id": "ord-1"}, "stable", "stable-call")
    sandbox = ToolResult(False, call.tool_name, call.episode_id, "sandbox", error={"code": "denied"})

    first = CalibrationLogger().compare(call, None, sandbox, versions=versions)
    second = CalibrationLogger().compare(call, None, sandbox, versions=versions)
    assert first["record_id"] == second["record_id"]

