import json

from hybrid_mcp_rl import HybridEnvironment


def test_policy_conflict_is_logged_as_jsonl(tmp_path):
    path = tmp_path / "calibration.jsonl"
    env = HybridEnvironment(calibration_path=path)
    env.reset("conflict")
    result = env.call("create_refund", {"order_id": "ord-300", "reason": "late complaint"}, "conflict")
    assert result.executor_type == "sandbox" and not result.ok
    record = json.loads(path.read_text().strip())
    assert record["is_mismatch"] is True
    assert "success_mismatch" in record["differences"]
    assert "state_change_mismatch" in record["differences"]
    assert record["simulator_candidate"]["ok"] is True


def test_event_log_contains_state_transition():
    env = HybridEnvironment()
    env.call("send_coupon", {"user_id": "user-1", "amount": 5}, "audit")
    events = env.store.events("audit")
    assert len(events) == 1
    assert events[0]["state_before"] != events[0]["state_after"]

