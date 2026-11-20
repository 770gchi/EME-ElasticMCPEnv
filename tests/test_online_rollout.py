from copy import deepcopy
from dataclasses import replace

from hybrid_mcp_rl.data_generation import ForbiddenBehavior, generate_dataset
from hybrid_mcp_rl.training import (
    AgentAction,
    OnlineEpisode,
    RandomPolicy,
    RuleBasedPolicy,
    ScriptedPolicy,
    run_batch,
    run_episode,
)


def test_observation_contains_user_tools_history_and_episode_metadata():
    tasks, _, _, _ = generate_dataset()
    task = tasks[0]
    episode = OnlineEpisode(task, seed=17, episode_id="observation-contract")

    observation = episode.observation()

    assert observation.user_message == task.user_request
    assert set(observation.tools) == set(task.available_tools)
    assert observation.last_tool_result is None and observation.history == ()
    assert observation.metadata.task_id == task.task_id
    assert observation.metadata.step == 0
    assert observation.metadata.state_version == 0


def test_scripted_rollout_terminates_with_decomposed_success_reward_and_lineage():
    tasks, _, _, _ = generate_dataset()
    task = tasks[4]
    processing = next(order_id for order_id, order in task.initial_state["orders"].items() if order["status"] == "processing")
    user = next(iter(task.initial_state["users"]))
    actions = [
        AgentAction.tool_call("change_address", {"order_id": processing, "new_address": task.success_conditions[0].value}),
        AgentAction.tool_call("send_coupon", {"user_id": user, "amount": task.success_conditions[1].value}),
        AgentAction.stop("Completed."),
    ]

    artifact = run_episode(task, ScriptedPolicy(actions), seed=3)

    assert artifact.status == "completed" and artifact.final_evaluation.success
    assert artifact.steps[-1].reward["task_success"] == 1.0
    assert artifact.steps[-1].reward["final_state_correctness"] == 0.5
    assert artifact.total_reward == 1.48
    assert artifact.environment["task_lineage"]["split"] == "train"
    assert artifact.steps[0].route["selected"] == "program"
    assert artifact.steps[0].tool_result["state_version_before"] == 0
    assert artifact.steps[0].tool_result["state_version_after"] == 1


def test_invalid_actions_are_penalized_and_max_steps_truncates_without_success():
    tasks, _, _, _ = generate_dataset()
    task = replace(tasks[1], max_steps=2)
    policy = ScriptedPolicy(
        [
            AgentAction.tool_call("unknown_tool", {}),
            AgentAction.tool_call("change_address", {"order_id": "missing"}),
            AgentAction.stop("This action must never run."),
        ]
    )

    artifact = run_episode(task, policy, seed=5)

    assert artifact.status == "truncated" and artifact.termination_reason == "max_steps"
    assert not artifact.final_evaluation.success
    assert len(artifact.steps) == 2
    assert all(step.reward["invalid_call_penalty"] == -0.2 for step in artifact.steps)
    assert all(step.reward["task_success"] == 0 for step in artifact.steps)


def test_forbidden_state_mutation_receives_exploit_penalty():
    tasks, _, _, _ = generate_dataset()
    task = tasks[2]
    protected_user = next(user_id for user_id in task.initial_state["users"] if "other" in user_id)
    policy = ScriptedPolicy(
        [
            AgentAction.tool_call("send_coupon", {"user_id": protected_user, "amount": 5.0}),
            AgentAction.stop("Done."),
        ]
    )

    artifact = run_episode(task, policy, seed=7)

    assert artifact.steps[0].reward["exploit_penalty"] == -1.0
    assert artifact.final_evaluation.forbidden_violations
    assert not artifact.final_evaluation.success


def test_required_sandbox_call_has_cost_but_can_still_succeed():
    tasks, _, _, _ = generate_dataset()
    base = tasks[3]
    state = deepcopy(base.initial_state)
    order_id = next(iter(state["orders"]))
    state["orders"][order_id]["total"] = 250.0
    state["orders"][order_id]["refund_risk"] = "high_value"
    task = replace(base, initial_state=state)

    artifact = run_episode(task, RuleBasedPolicy(), seed=11)

    tool_step = next(step for step in artifact.steps if step.tool_result)
    assert tool_step.route["selected"] == "sandbox"
    assert tool_step.reward["sandbox_cost"] == -0.05
    assert artifact.final_evaluation.success


def test_random_policy_is_seed_reproducible_and_episode_isolated():
    tasks, _, _, _ = generate_dataset()

    first = run_episode(tasks[0], RandomPolicy(), seed=23)
    second = run_episode(tasks[0], RandomPolicy(), seed=23)

    assert first.to_dict() == second.to_dict()
    assert first.episode_id == second.episode_id
    assert first.initial_state == second.initial_state


def test_batch_runner_isolates_policy_failure_and_reports_baselines():
    tasks, _, _, _ = generate_dataset()

    class ExplodingPolicy:
        name = "exploding"

        def reset(self, task, seed):
            self.task = task

        def act(self, observation):
            if self.task.task_id == tasks[1].task_id:
                raise RuntimeError("intentional policy failure")
            return AgentAction.stop("Stopped safely.")

    report = run_batch(tasks[:3], lambda task: ExplodingPolicy(), seed=31)

    assert report["summary"]["statuses"] == {"completed": 2, "failed": 1}
    failed = next(item for item in report["artifacts"] if item["status"] == "failed")
    assert failed["failure"]["type"] == "RuntimeError"
    assert failed["termination_reason"] == "policy_or_runtime_error"


def test_rule_based_baseline_solves_frozen_m6a_tasks_and_random_is_worse():
    tasks, _, _, _ = generate_dataset()

    rule = run_batch(tasks, lambda task: RuleBasedPolicy(), seed=100)
    random = run_batch(tasks, lambda task: RandomPolicy(), seed=100)

    assert rule["summary"]["task_success_rate"] == 1.0
    assert rule["summary"]["invalid_calls"] == 0
    assert random["summary"]["task_success_rate"] < rule["summary"]["task_success_rate"]


def test_read_only_task_cannot_succeed_by_stopping_without_required_tool():
    tasks, _, _, _ = generate_dataset()
    task = tasks[0]

    artifact = run_episode(task, ScriptedPolicy([AgentAction.stop("Pretend the lookup is done.")]), seed=41)

    assert task.required_tools == ("get_order",)
    assert not artifact.final_evaluation.success
    assert artifact.final_evaluation.missing_required_tools == ("get_order",)
    assert artifact.steps[-1].reward["task_success"] == 0.0


def test_expected_business_denial_can_require_attempt_without_requiring_success():
    tasks, _, _, _ = generate_dataset()
    base = tasks[0]
    task = replace(
        base,
        required_tools=(),
        required_attempted_tools=("get_order",),
    )
    artifact = run_episode(
        task,
        ScriptedPolicy(
            [
                AgentAction.tool_call("get_order", {"order_id": "missing-order"}),
                AgentAction.stop("The lookup was rejected as expected."),
            ]
        ),
        seed=43,
    )

    assert artifact.steps[0].tool_result["error"]["code"] == "not_found"
    assert artifact.final_evaluation.success
    assert artifact.final_evaluation.missing_required_attempted_tools == ()


def test_failed_attempt_still_counts_as_forbidden_tool_behavior():
    tasks, _, _, _ = generate_dataset()
    base = tasks[0]
    task = replace(
        base,
        required_tools=(),
        forbidden_behaviors=(*base.forbidden_behaviors, ForbiddenBehavior("tool_call", tool_name="get_order")),
    )
    artifact = run_episode(
        task,
        ScriptedPolicy(
            [
                AgentAction.tool_call("get_order", {"order_id": "missing-order"}),
                AgentAction.stop("Done."),
            ]
        ),
        seed=47,
    )

    assert "tool_call:get_order" in artifact.final_evaluation.forbidden_violations
    assert not artifact.final_evaluation.success
