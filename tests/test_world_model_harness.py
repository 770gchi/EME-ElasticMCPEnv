from copy import deepcopy

from hybrid_mcp_rl.benchmarks import HarnessAction, StatefulWorldModelHarness
from hybrid_mcp_rl.benchmarks.models import ReconstructionPrediction
from hybrid_mcp_rl.traces import Observation


class ScriptedBaseline:
    name = "scripted_test_world_model"

    def __init__(self):
        self.queries = []

    def predict(self, query):
        self.queries.append(query)
        if query.tool_name == "abstain":
            return ReconstructionPrediction.abstain("no evidence")
        after = deepcopy(query.state_before)
        after["counter"] += 1
        return ReconstructionPrediction(
            True,
            Observation(query.call_id, True, {"counter": after["counter"]}, None, query.state_before, after),
            confidence=0.75,
            provenance=("build:1",),
        )


def test_harness_maintains_state_history_versions_and_w2r_actions():
    baseline = ScriptedBaseline()
    harness = StatefulWorldModelHarness(baseline, episode_id="episode", initial_state={"counter": 0})

    first = harness.step(HarnessAction("increment", {"amount": 1}, "call-1", expected_state_version=0))
    second = harness.step(HarnessAction("increment", {"amount": 1}, "call-2", expected_state_version=1))

    assert first.state_version_after == 1 and second.state_version_after == 2
    assert harness.snapshot() == {"counter": 2}
    assert baseline.queries[1].history[0]["observation"]["data"] == {"counter": 1}
    assert harness.action_sequence()[0] == {
        "tool_name": "increment",
        "arguments": {"amount": 1},
        "call_id": "call-1",
        "expected_state_version": 0,
        "wm_ok": True,
        "wm_error_code": None,
    }


def test_harness_idempotency_version_conflict_and_abstention_do_not_mutate_state():
    baseline = ScriptedBaseline()
    harness = StatefulWorldModelHarness(baseline, episode_id="episode", initial_state={"counter": 0})
    action = HarnessAction("increment", {}, "same")

    first = harness.step(action)
    replay = harness.step(action)
    conflict = harness.step(HarnessAction("increment", {"different": True}, "same"))
    stale = harness.step(HarnessAction("increment", {}, "stale", expected_state_version=0))
    abstained = harness.step(HarnessAction("abstain", {}, "abstain"))

    assert first.supported and replay.idempotent_replay
    assert conflict.error["code"] == "idempotency_conflict"
    assert stale.error["code"] == "version_conflict"
    assert abstained.error["code"] == "world_model_abstain"
    assert harness.snapshot() == {"counter": 1}
    assert len(baseline.queries) == 2
    assert len(harness.history()) == 5
    assert len(harness.action_sequence()) == 5


def test_harness_rejects_prediction_with_wrong_call_id():
    class WrongCallBaseline:
        name = "wrong_call"

        def predict(self, query):
            return ReconstructionPrediction(
                True,
                Observation("other", True, {}, None, query.state_before, query.state_before),
            )

    harness = StatefulWorldModelHarness(WrongCallBaseline(), episode_id="episode", initial_state={"counter": 0})
    result = harness.step(HarnessAction("read", {}, "expected"))

    assert not result.supported
    assert result.error["code"] == "invalid_world_model_observation"
    assert harness.snapshot() == {"counter": 0}
