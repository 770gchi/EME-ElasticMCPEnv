"""Closed-loop task episode backed by a StatefulWorldModelHarness."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.benchmarks.harness import HarnessAction, StatefulWorldModelHarness
from hybrid_mcp_rl.benchmarks.runner import ReconstructionBaseline
from hybrid_mcp_rl.data_generation.models import TaskSpec
from hybrid_mcp_rl.data_generation.tool_schema import TOOL_SCHEMAS, validate_tool_arguments

from .models import AgentAction, EpisodeMetadata, RewardBreakdown, RewardConfig, RolloutObservation
from .reward import evaluate_task_state, step_reward


class WorldModelEpisode:
    """Run an existing Policy against predicted observations and persistent WM state."""

    def __init__(
        self,
        task: TaskSpec,
        baseline: ReconstructionBaseline,
        *,
        seed: int,
        episode_id: str,
        reward_config: RewardConfig | None = None,
    ) -> None:
        self.task = task
        self.baseline = baseline
        self.seed = seed
        self.episode_id = episode_id
        self.reward_config = reward_config or RewardConfig()
        self.harness = StatefulWorldModelHarness(baseline, episode_id=episode_id, initial_state=task.initial_state)
        self.initial_state = self.harness.snapshot()
        self.history: list[dict[str, Any]] = []
        self.attempted_tools: list[str] = []
        self.successful_tools: list[str] = []
        self.step_count = 0
        self.terminated = False
        self.truncated = False
        self.termination_reason: str | None = None
        self.last_tool_result: dict[str, Any] | None = None
        self._seen_violations: set[str] = set()

    def observation(self) -> RolloutObservation:
        return RolloutObservation(
            self.task.user_request,
            {name: TOOL_SCHEMAS[name] for name in self.task.available_tools},
            self.last_tool_result,
            tuple(self.history),
            EpisodeMetadata(
                self.episode_id,
                self.task.task_id,
                self.seed,
                self.step_count,
                self.task.max_steps,
                self.harness.state_version,
                self.terminated,
                self.truncated,
            ),
        )

    def step(self, action: AgentAction) -> tuple[RolloutObservation, RewardBreakdown, dict[str, Any] | None, None]:
        if self.terminated or self.truncated:
            raise RuntimeError("episode is already finished")
        self.step_count += 1
        invalid = False
        result: dict[str, Any] | None = None

        if action.kind == "tool_call":
            argument_errors = validate_tool_arguments(action.tool_name or "", action.arguments)
            if not action.tool_name or action.tool_name not in self.task.available_tools or argument_errors:
                invalid = True
                result = {"supported": False, "ok": False, "error": {"code": "invalid_action", "message": "Tool is unavailable or arguments do not match schema"}}
            else:
                self.attempted_tools.append(action.tool_name)
                call_id = action.call_id or f"{self.episode_id}:step:{self.step_count}"
                harness_result = self.harness.step(
                    HarnessAction(
                        action.tool_name,
                        action.arguments,
                        call_id,
                        expected_state_version=self.observation().metadata.state_version,
                    )
                )
                result = harness_result.to_dict()
                invalid = not harness_result.supported or not harness_result.ok
                if harness_result.supported and harness_result.ok:
                    self.successful_tools.append(action.tool_name)
            self.last_tool_result = result
        elif action.kind == "text":
            invalid = not isinstance(action.text, str) or not action.text.strip()
        elif action.kind == "stop":
            invalid = not isinstance(action.text, str) or not action.text.strip()
            self.terminated = True
            self.termination_reason = "agent_stop"
        else:
            invalid = True

        self.history.append({"action": action.to_dict(), "tool_result": result})
        evaluation = evaluate_task_state(
            self.task,
            self.initial_state,
            self.harness.snapshot(),
            tuple(self.successful_tools),
            tuple(self.attempted_tools),
        )
        violations = set(evaluation.forbidden_violations)
        new_violations = len(violations - self._seen_violations)
        self._seen_violations |= violations
        if not self.terminated and self.step_count >= self.task.max_steps:
            self.truncated = True
            self.termination_reason = "max_steps"
        reward = step_reward(
            self.reward_config,
            evaluation=evaluation,
            terminal=self.terminated,
            invalid_call=invalid,
            sandbox_call=False,
            count_step=action.kind != "stop",
            new_forbidden_violations=new_violations,
        )
        return self.observation(), reward, result, None

    def final_evaluation(self) -> Any:
        return evaluate_task_state(
            self.task,
            self.initial_state,
            self.harness.snapshot(),
            tuple(self.successful_tools),
            tuple(self.attempted_tools),
        )
