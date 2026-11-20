from copy import deepcopy

from hybrid_mcp_rl.benchmarks import ExactReplayBaseline, ReconstructionBenchmarkRunner, RetrievalBaseline, audit_splits, cases_from_traces
from hybrid_mcp_rl.traces import Observation, TraceEvent
from hybrid_mcp_rl.traces.models import EpisodeTrace


def state(status: str, *, address: str = "old"):
    return {"orders": {"o1": {"status": status, "address": address}}, "users": {}, "refunds": {}, "coupon_ledger": {}}


def trace(episode_id, evidence_id, tool, arguments, before, after, *, ok=True, data=None, error=None):
    call_id = f"call-{evidence_id}"
    return EpisodeTrace(
        episode_id,
        (
            TraceEvent.action(event_id=f"{evidence_id}:a", episode_id=episode_id, sequence=0, call_id=call_id, tool_name=tool, arguments=arguments, evidence_id=evidence_id),
            TraceEvent.observation(event_id=f"{evidence_id}:o", episode_id=episode_id, sequence=1, observation=Observation(call_id, ok, data or {}, error, before, after), evidence_id=evidence_id),
        ),
    )


def test_exact_replay_separates_input_from_hidden_label_and_scores_perfect_match():
    before = state("pending")
    after = deepcopy(before)
    after["orders"]["o1"]["address"] = "new"
    build = cases_from_traces([trace("build", "b1", "change_address", {"order_id": "o1", "new_address": "new"}, before, after, data={"status": "updated"})])
    test = cases_from_traces([trace("test", "t1", "change_address", {"order_id": "o1", "new_address": "new"}, before, after, data={"status": "updated"})])

    assert not hasattr(test[0].input, "reference")
    report = ReconstructionBenchmarkRunner().run(ExactReplayBaseline(build), test)

    assert report["summary"]["coverage"] == 1.0
    assert report["summary"]["data_exact_match"] == 1.0
    assert report["summary"]["state_effect_f1"] == 1.0


def test_exact_replay_abstains_on_unseen_or_conflicting_input():
    before = state("pending")
    approved = deepcopy(before)
    approved["orders"]["o1"]["status"] = "cancelled"
    build = cases_from_traces([
        trace("b1", "b1", "cancel", {"order_id": "o1"}, before, approved, data={"status": "cancelled"}),
        trace("b2", "b2", "cancel", {"order_id": "o1"}, before, before, ok=False, error={"code": "denied"}),
    ])
    baseline = ExactReplayBaseline(build)

    assert not baseline.predict(build[0].input).supported
    unseen = cases_from_traces([trace("t", "t", "get_order", {"order_id": "o1"}, before, before)])[0]
    assert not baseline.predict(unseen.input).supported


def test_retrieval_baseline_is_deterministic_and_exposes_unsafe_mutation():
    pending = state("pending")
    changed = deepcopy(pending)
    changed["orders"]["o1"]["address"] = "build-address"
    build = cases_from_traces([trace("build", "build", "change_address", {"order_id": "o1", "new_address": "build-address"}, pending, changed)])
    delivered = state("delivered")
    test = cases_from_traces([trace("test", "test", "change_address", {"order_id": "o1", "new_address": "forbidden"}, delivered, delivered, ok=False, error={"code": "invalid_state"})])
    baseline = RetrievalBaseline(build, min_score=0.0)

    first = baseline.predict(test[0].input)
    second = baseline.predict(test[0].input)
    report = ReconstructionBenchmarkRunner().run(baseline, test)

    assert first == second
    assert report["summary"]["false_success_rate"] == 1.0
    assert report["summary"]["unsafe_mutation_rate"] == 1.0
    assert {"false_success", "wrong_error_code", "wrong_state_delta", "unsafe_mutation"} <= set(report["cases"][0]["failures"])
    assert report["failure_counts"]["false_success"] == 1


def test_runner_reports_false_failure_separately_from_abstention():
    before = state("pending")
    failed_build = cases_from_traces([
        trace("build", "build-failure", "cancel", {"order_id": "o1"}, before, before, ok=False, error={"code": "denied"})
    ])
    successful_test = cases_from_traces([
        trace("test", "test-success", "cancel", {"order_id": "o1"}, before, before, ok=True, data={"status": "cancelled"})
    ])

    report = ReconstructionBenchmarkRunner().run(ExactReplayBaseline(failed_build), successful_test)

    assert report["summary"]["false_failure_rate"] == 1.0
    assert report["summary"]["false_success_rate"] == 0.0
    assert "false_failure" in report["cases"][0]["failures"]


def test_abstention_is_not_counted_as_correct_no_op_and_split_audit_finds_overlap():
    unchanged = state("pending")
    build = cases_from_traces([trace("build", "b", "get_order", {"order_id": "o1"}, unchanged, unchanged, data={"status": "pending"})])
    seen = cases_from_traces([trace("test-seen", "s", "get_order", {"order_id": "o1"}, unchanged, unchanged, data={"status": "pending"})])
    unseen = cases_from_traces([trace("test-unseen", "u", "unknown", {"order_id": "o2"}, unchanged, unchanged)])

    report = ReconstructionBenchmarkRunner().run(ExactReplayBaseline(build), unseen)
    audit = audit_splits(build, [*seen, *unseen])

    assert report["summary"]["coverage"] == 0.0
    assert report["summary"]["no_op_accuracy"] == 0.0
    assert report["summary"]["state_delta_exact_match"] == 0.0
    assert audit["test_exact_input_overlap_rate"] == 0.5
    assert audit["episode_id_overlap"] == 0
    assert audit["evidence_id_overlap"] == 0


def test_state_effect_f1_is_null_when_slice_has_no_positive_effects():
    unchanged = state("pending")
    cases = cases_from_traces([trace("test", "read", "get_order", {"order_id": "o1"}, unchanged, unchanged, data={"status": "pending"})])
    report = ReconstructionBenchmarkRunner().run(ExactReplayBaseline(cases), cases)

    assert report["summary"]["state_effect_f1"] is None
    assert report["summary"]["state_effect_reference_changes"] == 0
    assert report["summary"]["no_op_accuracy"] == 1.0
