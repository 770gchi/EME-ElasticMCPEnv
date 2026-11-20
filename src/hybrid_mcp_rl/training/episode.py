"""Single online episode with explicit action, termination, and reward semantics."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.data_generation.models import TaskSpec
from hybrid_mcp_rl.data_generation.tool_schema import TOOL_SCHEMAS, validate_tool_arguments
from hybrid_mcp_rl.service import HybridEnvironment

from .models import AgentAction, EpisodeMetadata, RewardBreakdown, RewardConfig, RolloutObservation
from .reward import evaluate_task_state, step_reward


class OnlineEpisode:
    def __init__(self, task: TaskSpec, *, seed: int, episode_id: str, reward_config: RewardConfig | None = None) -> None:
        self.task = task
        self.seed = seed
        self.episode_id = episode_id
        self.reward_config = reward_config or RewardConfig()
        self.environment = HybridEnvironment(seed_state=task.initial_state)
        self.initial_state = self.environment.reset(episode_id)
        self.history: list[dict[str, Any]] = []
        self.called_tools: list[str] = []
        self.successful_tools: list[str] = []
        self.step_count = 0
        self.terminated = False
        self.truncated = False
        self.termination_reason: str | None = None
        self.last_tool_result: dict[str, Any] | None = None
        self._seen_violations: set[str] = set()

    def close(self) -> None:
        self.environment.close()

    def __enter__(self) -> "OnlineEpisode":
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> None:
        self.close()

    def observation(self) -> RolloutObservation:
        version = self.environment.store.get_state_version(self.episode_id)
        return RolloutObservation(
            self.task.user_request,
            {name: TOOL_SCHEMAS[name] for name in self.task.available_tools},
            self.last_tool_result,
            tuple(self.history),
            EpisodeMetadata(self.episode_id, self.task.task_id, self.seed, self.step_count, self.task.max_steps, version, self.terminated, self.truncated),
        )

    def step(self, action: AgentAction) -> tuple[RolloutObservation, RewardBreakdown, dict[str, Any] | None, dict[str, Any] | None]:
        if self.terminated or self.truncated:
            raise RuntimeError("episode is already finished")
        self.step_count += 1
        invalid = False
        result: dict[str, Any] | None = None
        route: dict[str, Any] | None = None

        if action.kind == "tool_call":
            if not action.tool_name or action.tool_name not in self.task.available_tools or validate_tool_arguments(action.tool_name or "", action.arguments):
                invalid = True
                result = {"ok": False, "error": {"code": "invalid_action", "message": "Tool is unavailable or arguments do not match schema"}}
            else:
                call_id = action.call_id or f"{self.episode_id}:step:{self.step_count}"
                tool_result = self.environment.call(action.tool_name, action.arguments, self.episode_id, call_id)
                result = tool_result.to_dict()
                route = self.environment.route_log[-1]["decision"] if self.environment.route_log else None
                self.called_tools.append(action.tool_name)
                if tool_result.ok:
                    self.successful_tools.append(action.tool_name)
                invalid = not tool_result.ok
            self.last_tool_result = result
        elif action.kind == "text":
            if not isinstance(action.text, str) or not action.text.strip():
                invalid = True
        elif action.kind == "stop":
            if not isinstance(action.text, str) or not action.text.strip():
                invalid = True
            self.terminated = True
            self.termination_reason = "agent_stop"
        else:
            invalid = True

        self.history.append({"action": action.to_dict(), "tool_result": result})
        current_state = self.environment.store.snapshot(self.episode_id)
        evaluation = evaluate_task_state(
            self.task,
            self.initial_state,
            current_state,
            tuple(self.successful_tools),
            tuple(self.called_tools),
        )
        violations = set(evaluation.forbidden_violations)
        new_violations = len(violations - self._seen_violations)
        self._seen_violations |= violations

        if not self.terminated and self.step_count >= self.task.max_steps:
            self.truncated = True
            self.termination_reason = "max_steps"
        terminal_for_reward = self.terminated
        reward = step_reward(
            self.reward_config,
            evaluation=evaluation,
            terminal=terminal_for_reward,
            invalid_call=invalid,
            sandbox_call=bool(result and result.get("executor_type") == "sandbox"),
            count_step=action.kind != "stop",
            new_forbidden_violations=new_violations,
        )
        return self.observation(), reward, result, route

    def final_evaluation(self) -> Any:
        state = self.environment.store.snapshot(self.episode_id)
        return evaluate_task_state(
            self.task,
            self.initial_state,
            state,
            tuple(self.successful_tools),
            tuple(self.called_tools),
        )
