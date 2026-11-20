import json
from copy import deepcopy

import pytest

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.traces import Observation, TraceEvent, extract_transitions, load_jsonl, validate_episode
from hybrid_mcp_rl.traces.models import EpisodeTrace


def canonical_state():
    return {
        "orders": {"ord-1": {"order_id": "ord-1", "status": "delivered", "version": 0}},
        "users": {"user-1": {"user_id": "user-1", "coupon_balance": 0.0}},
        "refunds": {},
        "coupon_ledger": {},
    }


def test_canonical_trace_loads_and_validates(tmp_path):
    before = canonical_state()
    after = deepcopy(before)
    after["orders"]["ord-1"].update({"status": "refunded", "version": 1})
    action = TraceEvent.action(event_id="e1", episode_id="ep", sequence=0, call_id="c1", tool_name="create_refund", arguments={"order_id": "ord-1"}, evidence_id="trace-1")
    observation = TraceEvent.observation(
        event_id="e2",
        episode_id="ep",
        sequence=1,
        observation=Observation("c1", True, {"status": "approved"}, state_before=before, state_after=after),
        evidence_id="trace-1",
    )
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(json.dumps(event.to_dict()) for event in (action, observation)) + "\n")

    traces = load_jsonl(path)
    report = validate_episode(traces[0])

    assert report.valid and report.warning_count == 0
    assert traces[0].evidence_ids() == {"trace-1"}
    assert extract_transitions(before, after)[0].operation == "update"


def test_delta_matches_executable_environment_transitions():
    env = HybridEnvironment()
    result = env.call("send_coupon", {"user_id": "user-1", "amount": 8}, "trace-delta", "trace-call")

    extracted = [transition.to_dict() for transition in extract_transitions(result.state_before, result.state_after)]
    assert extracted == result.transitions


def test_delta_extracts_create_update_and_delete():
    before = canonical_state()
    before["refunds"]["old"] = {"refund_id": "old"}
    after = deepcopy(before)
    after["users"]["user-1"]["coupon_balance"] = 5.0
    after["refunds"].pop("old")
    after["coupon_ledger"]["new"] = {"ledger_id": "new", "amount": 5.0}

    transitions = extract_transitions(before, after)
    assert {(item.entity_type, item.operation) for item in transitions} == {
        ("user", "update"),
        ("refund", "delete"),
        ("coupon_ledger", "create"),
    }


def test_validator_rejects_orphan_and_non_contiguous_events():
    orphan = TraceEvent.observation(
        event_id="orphan",
        episode_id="bad",
        sequence=2,
        observation=Observation("missing", False, error={"code": "missing"}),
    )
    report = validate_episode(EpisodeTrace("bad", (orphan,)))
    codes = {issue.code for issue in report.issues}

    assert not report.valid
    assert {"non_contiguous_sequence", "orphan_observation"} <= codes


def test_legacy_trace_adapter_preserves_evidence_and_warns_about_state(tmp_path):
    path = tmp_path / "legacy.jsonl"
    path.write_text(json.dumps({"trace_id": "legacy-1", "episode_id": "ep", "tool": "get_order", "arguments": {"order_id": "o1"}, "state": {"status": "delivered"}, "outcome": {"status": "ok"}}) + "\n")

    trace = load_jsonl(path)[0]
    report = validate_episode(trace)

    assert report.valid
    assert report.warning_count == 1
    assert trace.evidence_ids() == {"legacy-1"}


def test_loader_reports_invalid_json_line(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"event_id":\n')
    with pytest.raises(ValueError, match="line 1"):
        load_jsonl(path)


def test_generic_external_state_is_valid_but_not_a_local_canonical_transition():
    action = TraceEvent.action(event_id="a", episode_id="external", sequence=0, call_id="c", tool_name="lookup", arguments={})
    observation = TraceEvent.observation(
        event_id="o",
        episode_id="external",
        sequence=1,
        observation=Observation("c", True, {"result": "ok"}, state_before={"external_records": {}}, state_after={"external_records": {}}),
    )

    report = validate_episode(EpisodeTrace("external", (action, observation)))

    assert report.valid
    with pytest.raises(ValueError, match="missing state collection"):
        extract_transitions({"external_records": {}}, {"external_records": {}})

