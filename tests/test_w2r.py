from hybrid_mcp_rl.evaluation import ReplayAction, ReplayGoal, W2RChecker, W2REpisode, w2r_episode_from_rollout
import pytest
from hybrid_mcp_rl.data_generation import generate_dataset
from hybrid_mcp_rl.training.models import AgentAction, RolloutArtifact, RolloutStep, TaskStateEvaluation


def test_w2r_replays_actions_in_router_free_reference_and_scores_final_goal():
    episode = W2REpisode(
        "successful",
        (ReplayAction("change_address", {"order_id": "ord-400", "new_address": "10 Replay Street"}, wm_ok=True),),
        {"orders.ord-400.address": "10 Replay Street"},
        wm_success=True,
        real_success=True,
    )

    report = W2RChecker().run([episode])

    assert report["summary"]["w2r_success_rate"] == 1.0
    assert report["summary"]["consistency_ratio"] == 1.0
    assert report["summary"]["false_success_rate"] == 0.0
    assert report["episodes"][0]["first_divergence_step"] is None


def test_w2r_detects_false_success_and_first_observation_divergence():
    episode = W2REpisode(
        "false-success",
        (ReplayAction("change_address", {"order_id": "ord-100", "new_address": "99 Invalid Road"}, wm_ok=True),),
        {"orders.ord-100.address": "99 Invalid Road"},
        wm_success=True,
        real_success=True,
    )

    report = W2RChecker().run([episode])
    case = report["episodes"][0]

    assert not case["w2r_success"] and case["false_success"]
    assert case["first_divergence_step"] == 0
    assert report["summary"]["false_success_rate"] == 1.0
    assert report["summary"]["consistency_ratio"] == 0.0


def test_w2r_preserves_call_id_idempotency_during_reference_replay():
    action = ReplayAction("send_coupon", {"user_id": "user-1", "amount": 5}, call_id="same", wm_ok=True)
    episode = W2REpisode(
        "idempotent",
        (action, action),
        {"users.user-1.coupon_balance": 5.0},
        wm_success=True,
    )

    report = W2RChecker().run([episode])

    assert report["episodes"][0]["w2r_success"]
    assert report["episodes"][0]["actions"][1]["idempotent_replay"]
    assert report["summary"]["real_success_rate"] is None
    assert report["summary"]["consistency_ratio"] is None


def test_w2r_reports_version_conflict_without_mutating_reference_state():
    episode = W2REpisode(
        "stale",
        (
            ReplayAction("send_coupon", {"user_id": "user-1", "amount": 3}, expected_state_version=0, wm_ok=True),
            ReplayAction(
                "change_address",
                {"order_id": "ord-400", "new_address": "20 Stale Street"},
                expected_state_version=0,
                wm_ok=True,
            ),
        ),
        {"users.user-1.coupon_balance": 3.0, "orders.ord-400.address": "4 Change Ave"},
        wm_success=True,
    )

    report = W2RChecker().run([episode])

    assert report["episodes"][0]["w2r_success"]
    assert report["episodes"][0]["actions"][1]["reference_error_code"] == "version_conflict"
    assert report["episodes"][0]["first_divergence_step"] == 1


def test_consistency_ratio_uses_only_episodes_with_matching_real_labels():
    labeled = W2REpisode(
        "labeled",
        (ReplayAction("get_order", {"order_id": "ord-100"}, wm_ok=True),),
        {"orders.ord-100.status": "delivered"},
        wm_success=True,
        real_success=True,
    )
    unlabeled_failure = W2REpisode(
        "unlabeled",
        (ReplayAction("get_order", {"order_id": "missing"}, wm_ok=False, wm_error_code="not_found"),),
        {"orders.ord-100.status": "missing"},
        wm_success=False,
        real_success=None,
    )

    report = W2RChecker().run([labeled, unlabeled_failure])

    assert report["summary"]["w2r_success_rate"] == 0.5
    assert report["summary"]["w2r_success_rate_real_labeled"] == 1.0
    assert report["summary"]["consistency_ratio"] == 1.0


def test_w2r_input_contract_rejects_invalid_types_and_paths():
    with pytest.raises(ValueError, match="non-negative"):
        ReplayAction("get_order", {}, expected_state_version=-1)
    with pytest.raises(ValueError, match="wm_success"):
        W2REpisode("bad", (ReplayAction("get_order", {}),), {"x": 1}, wm_success=1)
    with pytest.raises(ValueError, match="invalid final-state path"):
        W2RChecker().run([W2REpisode("bad-path", (ReplayAction("get_order", {"order_id": "ord-100"}),), {"": 1}, False)])


def test_structured_goals_support_exists_absent_and_not_equals():
    episode = W2REpisode(
        "operators",
        (ReplayAction("get_order", {"order_id": "ord-100"}),),
        {},
        True,
        goal_conditions=(
            ReplayGoal("orders.ord-100", "exists"),
            ReplayGoal("orders.missing", "absent"),
            ReplayGoal("orders.ord-100.status", "not_equals", "cancelled"),
        ),
    )

    assert W2RChecker().run([episode])["episodes"][0]["w2r_success"]


def test_rollout_conversion_preserves_tool_calls_versions_observations_and_task_goals():
    task = generate_dataset(11)[0][0]
    action = AgentAction.tool_call("get_order", {"order_id": next(iter(task.initial_state["orders"]))})
    step = RolloutStep(
        index=0,
        observation={"metadata": {"state_version": 0}},
        action=action.to_dict(),
        tool_result={"ok": True, "data": {"seen": True}, "error": None, "state_after": task.initial_state},
        route=None,
        reward={},
        next_observation={},
        terminated=False,
        truncated=False,
        termination_reason=None,
    )
    artifact = RolloutArtifact(
        run_id="run",
        task_id=task.task_id,
        episode_id="episode",
        policy="policy",
        seed=7,
        status="completed",
        termination_reason="agent_stop",
        steps=(step,),
        total_reward=1.0,
        final_evaluation=TaskStateEvaluation(True, 1.0, 1, 1, ()),
        initial_state=task.initial_state,
        final_state=task.initial_state,
        environment={},
    )

    converted = w2r_episode_from_rollout(task, artifact, real_success=True)

    assert converted.actions[0].call_id == "episode:step:1"
    assert converted.actions[0].expected_state_version is None
    assert converted.metadata["wm_state_versions"] == [0]
    assert converted.actions[0].wm_ok is True
    assert converted.actions[0].wm_data == {"seen": True}
    assert converted.actions[0].wm_state_after == task.initial_state
    assert converted.goal_conditions
    assert converted.initial_state == task.initial_state
    assert converted.required_tools == task.required_tools
    assert converted.unchanged_paths
    assert converted.wm_success and converted.real_success


def test_w2r_enforces_required_successful_tools_and_forbidden_behavior():
    missing_required = W2REpisode(
        "missing-required",
        (ReplayAction("get_order", {"order_id": "missing"}),),
        {"orders.ord-100.status": "delivered"},
        True,
        required_tools=("get_order",),
    )
    forbidden_call = W2REpisode(
        "forbidden-call",
        (ReplayAction("get_order", {"order_id": "ord-100"}),),
        {"orders.ord-100.status": "delivered"},
        True,
        forbidden_tools=("get_order",),
    )
    forbidden_change = W2REpisode(
        "forbidden-change",
        (ReplayAction("change_address", {"order_id": "ord-400", "new_address": "99 Changed Street"}),),
        {"orders.ord-400.address": "99 Changed Street"},
        True,
        unchanged_paths=("orders.ord-400.address",),
    )

    report = W2RChecker().run([missing_required, forbidden_call, forbidden_change])

    assert not any(item["w2r_success"] for item in report["episodes"])
    assert not report["episodes"][0]["required_tool_checks"]["get_order"]
    assert not report["episodes"][1]["forbidden_tool_checks"]["get_order"]
    assert not report["episodes"][2]["unchanged_path_checks"]["orders.ord-400.address"]


def test_w2r_can_require_a_failed_tool_attempt_for_expected_denial_tasks():
    episode = W2REpisode(
        "expected-denial",
        (ReplayAction("get_order", {"order_id": "missing"}, wm_ok=False, wm_error_code="not_found"),),
        {"orders.ord-100.status": "delivered"},
        wm_success=True,
        real_success=True,
        required_attempted_tools=("get_order",),
    )

    case = W2RChecker().run([episode])["episodes"][0]

    assert case["w2r_success"]
    assert case["required_attempted_tool_checks"] == {"get_order": True}
    assert case["actions"][0]["reference_error_code"] == "not_found"
