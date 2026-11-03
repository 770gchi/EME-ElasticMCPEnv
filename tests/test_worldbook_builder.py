from copy import deepcopy

from hybrid_mcp_rl.traces.models import EpisodeTrace, Observation, TraceEvent
from hybrid_mcp_rl.worldbook.builder import BuildConfig, build_worldbook


def make_refund_trace(evidence_id: str, days: int, total: float, *, approved: bool = True) -> EpisodeTrace:
    episode_id = f"episode-{evidence_id}"
    call_id = f"call-{evidence_id}"
    before = {
        "orders": {
            "ord-1": {
                "order_id": "ord-1",
                "user_id": "user-1",
                "status": "delivered",
                "total": total,
                "address": "1 Trace Street",
                "days_since_delivery": days,
                "refund_risk": "normal",
                "refunded": False,
                "version": 0,
            }
        },
        "users": {"user-1": {"user_id": "user-1", "coupon_balance": 0.0}},
        "refunds": {},
        "coupon_ledger": {},
    }
    after = deepcopy(before)
    if approved:
        after["orders"]["ord-1"].update({"status": "refunded", "refunded": True, "version": 1})
        after["refunds"][call_id] = {"refund_id": call_id, "order_id": "ord-1", "amount": total, "reason": "trace", "executor_type": "sandbox", "call_id": call_id}
    action = TraceEvent.action(
        event_id=f"{evidence_id}:action",
        episode_id=episode_id,
        sequence=0,
        call_id=call_id,
        tool_name="create_refund",
        arguments={"order_id": "ord-1", "reason": "trace"},
        evidence_id=evidence_id,
    )
    observation = TraceEvent.observation(
        event_id=f"{evidence_id}:observation",
        episode_id=episode_id,
        sequence=1,
        observation=Observation(
            call_id,
            approved,
            {"status": "approved" if approved else "denied", "amount": total},
            None if approved else {"code": "policy_denied"},
            before,
            after,
        ),
        evidence_id=evidence_id,
    )
    return EpisodeTrace(episode_id, (action, observation))


def test_builder_aggregates_support_and_scores_held_out_accuracy():
    train = [make_refund_trace("trace-1", 5, 40), make_refund_trace("trace-2", 10, 60)]
    held_out = [make_refund_trace("held-out-1", 8, 50)]

    result = build_worldbook(train, held_out, config=BuildConfig(min_evidence=2))
    rule = result.package["rules"][0]

    assert rule["preconditions"]["status"] == "delivered"
    assert rule["preconditions"]["max_days_since_delivery"] == 10
    assert rule["preconditions"]["max_total"] == 60
    assert rule["state_effect"] == {"refunded": True, "status": "refunded"}
    assert rule["statistics"]["support"] == 2
    assert rule["statistics"]["held_out_accuracy"] == 1.0
    assert rule["executable"] is True
    assert rule["confidence"] == 1.0
    assert result.report["coverage"] == 1.0


def test_builder_detects_overlapping_conflicting_outcomes():
    traces = [make_refund_trace("approved", 10, 50), make_refund_trace("denied", 8, 40, approved=False)]
    result = build_worldbook(traces, config=BuildConfig(min_evidence=1))

    assert len(result.package["rules"]) == 2
    assert result.report["overlap_conflicts"]
    assert any(rule["statistics"]["conflict"] > 0 for rule in result.package["rules"])
    assert all(not rule["executable"] or rule["state_effect"] for rule in result.package["rules"])


def test_manifest_hash_is_deterministic_and_changes_with_sources():
    traces = [make_refund_trace("trace-1", 5, 40), make_refund_trace("trace-2", 10, 60)]
    first = build_worldbook(traces, source_hashes={"train.jsonl": "abc"})
    second = build_worldbook(traces, source_hashes={"train.jsonl": "abc"})
    changed = build_worldbook(traces, source_hashes={"train.jsonl": "def"})

    assert first.package["manifest"]["content_hash"] == second.package["manifest"]["content_hash"]
    assert first.package["manifest"]["content_hash"] != changed.package["manifest"]["content_hash"]


def test_wrong_held_out_outcome_reduces_executable_confidence_to_zero():
    train = [make_refund_trace("trace-1", 5, 40), make_refund_trace("trace-2", 10, 60)]
    held_out = [make_refund_trace("held-out-denied", 8, 50, approved=False)]
    result = build_worldbook(train, held_out)
    approved = next(rule for rule in result.package["rules"] if rule["state_effect"])

    assert approved["statistics"]["held_out_accuracy"] == 0.0
    assert approved["confidence"] == 0.0

