from copy import deepcopy
from dataclasses import replace

import pytest

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.traces.models import EpisodeTrace, Observation, TraceEvent
from hybrid_mcp_rl.worldbook.lifecycle import WorldbookRegistry, proposal_from_record, validate_proposal


BASE_WORLDBOOK = {
    "version": 1,
    "rules": [
        {
            "rule_id": "refund-delivered-within-60-days",
            "tool": "create_refund",
            "preconditions": {"status": ["delivered"], "max_days_since_delivery": 60, "max_total": 150.0, "refunded": False},
            "state_effect": {"refunded": True, "status": "refunded"},
            "response_template": {"status": "approved"},
            "evidence_ids": ["trace-1", "trace-2"],
            "confidence": 0.9,
        }
    ],
}


def refund_trace(evidence_id: str, days: int, *, approved: bool) -> EpisodeTrace:
    episode_id, call_id = f"ep-{evidence_id}", f"call-{evidence_id}"
    before = {
        "orders": {"ord-1": {"order_id": "ord-1", "user_id": "user-1", "status": "delivered", "total": 50.0, "address": "1 Test St", "days_since_delivery": days, "refund_risk": "normal", "refunded": False, "version": 0}},
        "users": {"user-1": {"user_id": "user-1", "coupon_balance": 0.0}},
        "refunds": {},
        "coupon_ledger": {},
    }
    after = deepcopy(before)
    if approved:
        after["orders"]["ord-1"].update({"status": "refunded", "refunded": True, "version": 1})
        after["refunds"][call_id] = {"refund_id": call_id, "order_id": "ord-1", "amount": 50.0, "reason": "test", "executor_type": "sandbox", "call_id": call_id}
    action = TraceEvent.action(event_id=f"{evidence_id}-a", episode_id=episode_id, sequence=0, call_id=call_id, tool_name="create_refund", arguments={"order_id": "ord-1", "reason": "test"}, evidence_id=evidence_id)
    observation = TraceEvent.observation(
        event_id=f"{evidence_id}-o",
        episode_id=episode_id,
        sequence=1,
        observation=Observation(call_id, approved, {"status": "approved"} if approved else {}, None if approved else {"code": "refund_window_expired"}, before, after),
        evidence_id=evidence_id,
    )
    return EpisodeTrace(episode_id, (action, observation))


def conflict_proposal():
    env = HybridEnvironment()
    env.call("create_refund", {"order_id": "ord-300", "reason": "late"}, "proposal", "proposal-call")
    return proposal_from_record(env.calibration.records[0], BASE_WORLDBOOK)


def test_calibration_generates_reviewable_precondition_patch():
    proposal = conflict_proposal()
    assert proposal is not None
    assert proposal.operation == "update"
    assert proposal.target_rule_id == "refund-delivered-within-60-days"
    assert proposal.patch == {"preconditions": {"max_days_since_delivery": 30}}
    assert proposal.status == "pending"


def test_missing_rule_success_generates_add_proposal():
    env = HybridEnvironment()
    env.call("create_refund", {"order_id": "ord-200", "reason": "high"}, "add-proposal", "add-call")
    proposal = proposal_from_record(env.calibration.records[0], BASE_WORLDBOOK)

    assert proposal is not None and proposal.operation == "add"
    assert proposal.target_rule_id is None
    assert proposal.patch["state_effect"] == {"refunded": True, "status": "refunded"}
    assert proposal.patch["evidence_ids"] == [f"calibration:{env.calibration.records[0]['record_id']}"]


def test_replay_validation_passes_fixed_rule_on_history_and_held_out():
    proposal = conflict_proposal()
    historical = [refund_trace("history-1", 5, approved=True), refund_trace("history-2", 20, approved=True)]
    held_out = [refund_trace("held-1", 10, approved=True), refund_trace("held-2", 45, approved=False)]

    validated = validate_proposal(proposal, BASE_WORLDBOOK, historical, held_out)

    assert validated.validation.passed
    assert validated.validation.historical_accuracy == 1.0
    assert validated.validation.held_out_accuracy == 1.0


def test_validation_without_held_out_cases_cannot_be_approved(tmp_path):
    proposal = conflict_proposal()
    validated = validate_proposal(proposal, BASE_WORLDBOOK, [refund_trace("history", 5, approved=True)], [])
    registry = WorldbookRegistry(tmp_path / "registry")
    registry.initialize(BASE_WORLDBOOK)
    registry.submit(validated)

    assert not validated.validation.passed
    with pytest.raises(ValueError, match="passed validation"):
        registry.review(validated.proposal_id, approve=True, reviewer="reviewer")


def test_human_review_promotion_and_rollback_are_auditable(tmp_path):
    proposal = validate_proposal(
        conflict_proposal(),
        BASE_WORLDBOOK,
        [refund_trace("history", 5, approved=True)],
        [refund_trace("held", 45, approved=False)],
    )
    registry = WorldbookRegistry(tmp_path / "registry")
    base_hash = registry.initialize(BASE_WORLDBOOK)
    registry.submit(proposal)
    reviewed = registry.review(proposal.proposal_id, approve=True, reviewer="alice")
    promoted_hash = registry.promote(proposal.proposal_id)

    assert reviewed.reviewer == "alice" and reviewed.status == "approved"
    assert promoted_hash != base_hash
    assert registry.active_document()["rules"][0]["preconditions"]["max_days_since_delivery"] == 30
    assert registry.load_proposal(proposal.proposal_id).status == "promoted"

    rolled_back = registry.rollback()
    assert rolled_back == base_hash
    assert registry.active_document()["rules"][0]["preconditions"]["max_days_since_delivery"] == 60


def test_rejected_proposal_cannot_be_promoted(tmp_path):
    proposal = validate_proposal(
        conflict_proposal(),
        BASE_WORLDBOOK,
        [refund_trace("history", 5, approved=True)],
        [refund_trace("held", 45, approved=False)],
    )
    registry = WorldbookRegistry(tmp_path / "registry")
    registry.initialize(BASE_WORLDBOOK)
    registry.submit(proposal)
    registry.review(proposal.proposal_id, approve=False, reviewer="bob")
    with pytest.raises(ValueError, match="approved"):
        registry.promote(proposal.proposal_id)


def test_stale_approved_proposal_cannot_overwrite_new_active_version(tmp_path):
    historical = [refund_trace("history", 5, approved=True)]
    held_out = [refund_trace("held", 45, approved=False)]
    first = validate_proposal(conflict_proposal(), BASE_WORLDBOOK, historical, held_out)
    second_raw = replace(
        conflict_proposal(),
        proposal_id="proposal-second",
        patch={"preconditions": {"max_days_since_delivery": 29}},
    )
    second = validate_proposal(second_raw, BASE_WORLDBOOK, historical, held_out)
    registry = WorldbookRegistry(tmp_path / "registry")
    registry.initialize(BASE_WORLDBOOK)
    for proposal in (first, second):
        registry.submit(proposal)
        registry.review(proposal.proposal_id, approve=True, reviewer="reviewer")

    registry.promote(first.proposal_id)
    with pytest.raises(ValueError, match="stale"):
        registry.promote(second.proposal_id)


