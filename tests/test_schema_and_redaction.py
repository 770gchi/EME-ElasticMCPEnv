import json

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.calibration.logger import CalibrationLogger
from hybrid_mcp_rl.common.models import ToolCall, ToolResult
from hybrid_mcp_rl.common.schema import CompatibilityPolicy


def test_local_capabilities_satisfy_default_compatibility_policy():
    capabilities = HybridEnvironment().capabilities()
    report = CompatibilityPolicy().check(capabilities)
    assert report.compatible
    assert not report.errors


def test_schema_policy_rejects_incompatible_and_missing_versions():
    capabilities = HybridEnvironment().capabilities()
    capabilities["environment_schema_version"] = 2
    capabilities["state_schema_version"] = 99
    capabilities["executors"].pop("sandbox")

    report = CompatibilityPolicy().check(capabilities)

    assert not report.compatible
    assert any("environment schema" in error for error in report.errors)
    assert any("state schema" in error for error in report.errors)
    assert any("sandbox" in error for error in report.errors)


def test_unknown_compatible_executor_is_warning_not_error():
    capabilities = HybridEnvironment().capabilities()
    capabilities["executors"]["experimental"] = {"version": "1"}
    report = CompatibilityPolicy().check(capabilities)

    assert report.compatible
    assert report.warnings == ("unknown optional executor: experimental",)


def test_calibration_jsonl_redacts_secrets_addresses_and_user_identifiers(tmp_path):
    path = tmp_path / "calibration.jsonl"
    logger = CalibrationLogger(path)
    call = ToolCall(
        "create_refund",
        {"order_id": "ord-1", "user_id": "private-user", "new_address": "10 Private Road", "api_key": "secret-key"},
        "redaction",
        "redaction-call",
    )
    state = {
        "orders": {"ord-1": {"address": "10 Private Road", "user_id": "private-user"}},
        "users": {"private-user": {"user_id": "private-user"}},
        "refunds": {},
        "coupon_ledger": {},
    }
    result = ToolResult(False, call.tool_name, call.episode_id, "sandbox", error={"code": "denied"}, state_before=state, state_after=state)

    record = logger.compare(call, None, result)
    serialized = path.read_text()

    assert "10 Private Road" not in serialized
    assert "secret-key" not in serialized
    assert "private-user" not in serialized
    assert "<redacted>" in serialized and "<redacted:" in serialized
    assert json.loads(serialized) == record

