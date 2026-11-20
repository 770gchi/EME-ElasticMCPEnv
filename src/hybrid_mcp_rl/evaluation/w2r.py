"""Action-sequence replay against an independent reference environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Protocol

from hybrid_mcp_rl.calibration.sandbox import ReferenceSandbox
from hybrid_mcp_rl.common.models import RouteDecision, ToolCall, ToolResult
from hybrid_mcp_rl.envs.program import ProgramExecutor
from hybrid_mcp_rl.envs.store import EpisodeStore


@dataclass(frozen=True, slots=True)
class ReplayAction:
    tool_name: str
    arguments: dict[str, Any]
    call_id: str | None = None
    expected_state_version: int | None = None
    wm_ok: bool | None = None
    wm_error_code: str | None = None
    wm_data: dict[str, Any] | None = None
    wm_state_after: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.tool_name or not isinstance(self.arguments, dict):
            raise ValueError("replay action requires a tool name and argument object")
        if self.expected_state_version is not None and (isinstance(self.expected_state_version, bool) or not isinstance(self.expected_state_version, int) or self.expected_state_version < 0):
            raise ValueError("expected_state_version must be a non-negative integer")
        if self.wm_ok is not None and not isinstance(self.wm_ok, bool):
            raise ValueError("wm_ok must be boolean or null")
        if self.wm_data is not None and not isinstance(self.wm_data, dict):
            raise ValueError("wm_data must be an object or null")
        if self.wm_state_after is not None and not isinstance(self.wm_state_after, dict):
            raise ValueError("wm_state_after must be an object or null")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ReplayAction":
        allowed = {
            "tool_name",
            "arguments",
            "call_id",
            "expected_state_version",
            "wm_ok",
            "wm_error_code",
            "wm_data",
            "wm_state_after",
        }
        if set(value) - allowed:
            raise ValueError("unknown replay action fields")
        return cls(**value)


@dataclass(frozen=True, slots=True)
class ReplayGoal:
    path: str
    operator: Literal["equals", "not_equals", "exists", "absent"] = "equals"
    value: Any = None

    def __post_init__(self) -> None:
        if not self.path or self.operator not in {"equals", "not_equals", "exists", "absent"}:
            raise ValueError("invalid replay goal")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ReplayGoal":
        allowed = {"path", "operator", "value"}
        if set(value) - allowed:
            raise ValueError("unknown replay goal fields")
        return cls(value["path"], value.get("operator", "equals"), value.get("value"))


@dataclass(frozen=True, slots=True)
class W2REpisode:
    episode_id: str
    actions: tuple[ReplayAction, ...]
    final_state: dict[str, Any]
    wm_success: bool
    real_success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    goal_conditions: tuple[ReplayGoal, ...] = ()
    initial_state: dict[str, Any] | None = None
    required_tools: tuple[str, ...] = ()
    required_attempted_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    unchanged_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.episode_id or not isinstance(self.actions, tuple):
            raise ValueError("W2R episode requires an id and action tuple")
        if not isinstance(self.final_state, dict) or not isinstance(self.wm_success, bool):
            raise ValueError("W2R final_state must be an object and wm_success must be boolean")
        if self.real_success is not None and not isinstance(self.real_success, bool):
            raise ValueError("real_success must be boolean or null")
        if not isinstance(self.metadata, dict):
            raise ValueError("metadata must be an object")
        if self.initial_state is not None and not isinstance(self.initial_state, dict):
            raise ValueError("initial_state must be an object or null")
        for values in (self.required_tools, self.required_attempted_tools, self.forbidden_tools, self.unchanged_paths):
            if not isinstance(values, tuple) or any(not isinstance(value, str) or not value for value in values):
                raise ValueError("tool/path constraints must be non-empty string tuples")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "W2REpisode":
        allowed = {
            "episode_id", "actions", "final_state", "wm_success", "real_success", "metadata",
            "goal_conditions", "initial_state", "required_tools", "required_attempted_tools", "forbidden_tools", "unchanged_paths",
        }
        if set(value) - allowed:
            raise ValueError("unknown W2R episode fields")
        normalized = dict(value)
        normalized["actions"] = tuple(ReplayAction.from_dict(action) for action in value.get("actions", []))
        normalized["goal_conditions"] = tuple(ReplayGoal.from_dict(goal) for goal in value.get("goal_conditions", []))
        for field_name in ("required_tools", "required_attempted_tools", "forbidden_tools", "unchanged_paths"):
            normalized[field_name] = tuple(value.get(field_name, []))
        return cls(**normalized)


class ReferenceReplayEnvironment(Protocol):
    def reset(self, episode_id: str) -> dict[str, Any]: ...
    def step(self, call: ToolCall) -> ToolResult: ...
    def snapshot(self, episode_id: str) -> dict[str, Any]: ...
    def close(self) -> None: ...


def _error_code(result: ToolResult) -> str | None:
    return str(result.error.get("code")) if result.error and result.error.get("code") is not None else None


_MISSING = object()


def _get_path(value: dict[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _goal_met(state: dict[str, Any], goal: ReplayGoal) -> bool:
    actual = _get_path(state, goal.path)
    if goal.operator == "exists":
        return actual is not _MISSING
    if goal.operator == "absent":
        return actual is _MISSING
    if goal.operator == "equals":
        return actual is not _MISSING and actual == goal.value
    return actual is not _MISSING and actual != goal.value


class LocalReferenceEnvironment:
    """Router-free local reference: deterministic tools plus strict sandbox only."""

    def __init__(self, *, seed_state: dict[str, Any] | None = None) -> None:
        self.store = EpisodeStore(seed_state=seed_state)
        self.program = ProgramExecutor(self.store)
        self.sandbox = ReferenceSandbox(self.store)

    def reset(self, episode_id: str) -> dict[str, Any]:
        return self.store.reset(episode_id)

    def snapshot(self, episode_id: str) -> dict[str, Any]:
        return self.store.snapshot(episode_id)

    def close(self) -> None:
        self.store.close()

    def step(self, call: ToolCall) -> ToolResult:
        if not call.call_id:
            raise ValueError("reference replay requires a stable call_id")
        self.store.ensure_episode(call.episode_id)
        previous = self.store.event_by_call_id(call.episode_id, call.call_id)
        if previous is not None:
            if previous["call"] != call.to_dict():
                return ToolResult(
                    False,
                    call.tool_name,
                    call.episode_id,
                    previous["result"].get("executor_type", "program"),
                    error={"code": "idempotency_conflict", "message": "call_id was already used with a different call"},
                    call_id=call.call_id,
                )
            replay = ToolResult.from_dict(previous["result"])
            replay.idempotent_replay = True
            return replay

        with self.store.atomic():
            before = self.store.snapshot(call.episode_id)
            version_before = self.store.get_state_version(call.episode_id)
            if call.expected_state_version is not None and call.expected_state_version != version_before:
                result = ToolResult(
                    False,
                    call.tool_name,
                    call.episode_id,
                    "program",
                    error={
                        "code": "version_conflict",
                        "message": "Episode state changed after the caller's observation",
                        "expected": call.expected_state_version,
                        "actual": version_before,
                    },
                    call_id=call.call_id,
                )
                selected = "program"
            elif self.program.supports(call):
                result = self.program.execute(call)
                selected = "program"
            else:
                result = self.sandbox.execute(call)
                selected = "sandbox"
            after = self.store.snapshot(call.episode_id)
            version_after = self.store.increment_state_version(call.episode_id, version_before) if result.transitions else version_before
            result.state_before = before
            result.state_after = after
            result.state_version_before = version_before
            result.state_version_after = version_after
            decision = RouteDecision([selected], selected, "Independent reference replay", 1.0, 0.0)
            self.store.record_event(
                episode_id=call.episode_id,
                call_id=call.call_id,
                tool_name=call.tool_name,
                call=call.to_dict(),
                arguments=call.arguments,
                result=result.to_dict(),
                transitions=result.transitions,
                route=decision.to_dict(),
                before=before,
                after=after,
            )
        return result


class W2RChecker:
    def __init__(self, environment_factory: Callable[[W2REpisode], ReferenceReplayEnvironment] | None = None) -> None:
        self.environment_factory = environment_factory or (
            lambda episode: LocalReferenceEnvironment(seed_state=episode.initial_state)
        )

    def run(self, episodes: list[W2REpisode]) -> dict[str, Any]:
        if not episodes:
            raise ValueError("at least one W2R episode is required")
        if len({episode.episode_id for episode in episodes}) != len(episodes):
            raise ValueError("W2R episode ids must be unique")

        reports = []
        for episode in episodes:
            if not episode.actions:
                raise ValueError(f"W2R episode has no actions: {episode.episode_id}")
            if not episode.final_state and not episode.goal_conditions:
                raise ValueError(f"W2R episode has no final-state goal: {episode.episode_id}")
            environment = self.environment_factory(episode)
            try:
                initial_snapshot = environment.reset(episode.episode_id)
                action_reports = []
                successful_reference_tools: set[str] = set()
                attempted_reference_tools: set[str] = set()
                first_divergence: int | None = None
                for index, action in enumerate(episode.actions):
                    result = environment.step(
                        ToolCall(
                            action.tool_name,
                            action.arguments,
                            episode.episode_id,
                            action.call_id or f"w2r:{episode.episode_id}:{index}",
                            action.expected_state_version,
                        )
                    )
                    checks: dict[str, bool] = {}
                    attempted_reference_tools.add(action.tool_name)
                    if result.ok:
                        successful_reference_tools.add(action.tool_name)
                    if action.wm_ok is not None:
                        checks["ok"] = result.ok == action.wm_ok
                    if action.wm_error_code is not None or (action.wm_ok is not None and not action.wm_ok):
                        checks["error_code"] = _error_code(result) == action.wm_error_code
                    if action.wm_data is not None:
                        checks["data_exact"] = result.data == action.wm_data
                    if action.wm_state_after is not None:
                        checks["state_after_exact"] = result.state_after == action.wm_state_after
                    diverged = bool(checks) and not all(checks.values())
                    if diverged and first_divergence is None:
                        first_divergence = index
                    action_reports.append(
                        {
                            "index": index,
                            "tool_name": action.tool_name,
                            "reference_ok": result.ok,
                            "reference_error_code": _error_code(result),
                            "observation_checks": checks,
                            "diverged": diverged,
                            "state_version_after": result.state_version_after,
                            "idempotent_replay": result.idempotent_replay,
                        }
                    )
                final = environment.snapshot(episode.episode_id)
            finally:
                environment.close()
            if any(not isinstance(path, str) or not path for path in episode.final_state):
                raise ValueError(f"invalid final-state path: {episode.episode_id}")
            goals = [ReplayGoal(path, "equals", expected) for path, expected in episode.final_state.items()]
            goals.extend(episode.goal_conditions)
            goal_checks = {
                f"{goal.path}:{goal.operator}:{index}": _goal_met(final, goal)
                for index, goal in enumerate(goals)
            }
            required_tool_checks = {tool: tool in successful_reference_tools for tool in episode.required_tools}
            required_attempted_tool_checks = {
                tool: tool in attempted_reference_tools for tool in episode.required_attempted_tools
            }
            forbidden_tool_checks = {tool: tool not in attempted_reference_tools for tool in episode.forbidden_tools}
            unchanged_path_checks = {
                path: _get_path(initial_snapshot, path) == _get_path(final, path)
                for path in episode.unchanged_paths
            }
            w2r_success = all(
                [
                    *goal_checks.values(),
                    *required_tool_checks.values(),
                    *required_attempted_tool_checks.values(),
                    *forbidden_tool_checks.values(),
                    *unchanged_path_checks.values(),
                ]
            )
            reports.append(
                {
                    "episode_id": episode.episode_id,
                    "wm_success": episode.wm_success,
                    "real_success": episode.real_success,
                    "w2r_success": w2r_success,
                    "false_success": episode.wm_success and not w2r_success,
                    "first_divergence_step": first_divergence,
                    "goal_checks": goal_checks,
                    "required_tool_checks": required_tool_checks,
                    "required_attempted_tool_checks": required_attempted_tool_checks,
                    "forbidden_tool_checks": forbidden_tool_checks,
                    "unchanged_path_checks": unchanged_path_checks,
                    "actions": action_reports,
                    "metadata": episode.metadata,
                }
            )

        real = [report for report in reports if report["real_success"] is not None]
        real_rate = sum(bool(report["real_success"]) for report in real) / len(real) if real else None
        labeled_w2r_rate = sum(report["w2r_success"] for report in real) / len(real) if real else None
        w2r_rate = sum(report["w2r_success"] for report in reports) / len(reports)
        wm_rate = sum(report["wm_success"] for report in reports) / len(reports)
        wm_successes = sum(report["wm_success"] for report in reports)
        false_successes = sum(report["false_success"] for report in reports)
        action_checks = [
            checks
            for report in reports
            for action in report["actions"]
            for checks in [action["observation_checks"]]
        ]
        check_names = sorted({name for checks in action_checks for name in checks})
        observation_check_rates = {}
        for name in check_names:
            values = [checks[name] for checks in action_checks if name in checks]
            observation_check_rates[name] = {
                "checked": len(values),
                "matched": sum(values),
                "rate": sum(values) / len(values),
            }
        return {
            "schema_version": 1,
            "summary": {
                "episodes": len(reports),
                "real_success_rate": real_rate,
                "w2r_success_rate_real_labeled": labeled_w2r_rate,
                "wm_success_rate": wm_rate,
                "w2r_success_rate": w2r_rate,
                "consistency_ratio": labeled_w2r_rate / real_rate if real_rate and labeled_w2r_rate is not None else None,
                "false_success_rate": false_successes / wm_successes if wm_successes else 0.0,
                "observation_divergence_rate": sum(report["first_divergence_step"] is not None for report in reports) / len(reports),
                "observation_check_rates": observation_check_rates,
            },
            "counts": {
                "real_labeled": len(real),
                "wm_successes": wm_successes,
                "w2r_successes": sum(report["w2r_success"] for report in reports),
                "false_successes": false_successes,
                "observation_divergences": sum(report["first_divergence_step"] is not None for report in reports),
            },
            "episodes": reports,
        }


def w2r_episode_from_rollout(task: Any, artifact: Any, *, real_success: bool | None = None) -> W2REpisode:
    """Convert agent-visible actions and outcomes into local W2R input.

    Environment-owned state versions are retained as metadata but not imposed on
    Reference. Reference produces its own versions while replaying the same agent
    actions, just as it would during an independent execution.
    """

    if task.task_id != artifact.task_id:
        raise ValueError("task and rollout artifact ids do not match")
    actions: list[ReplayAction] = []
    for step in artifact.steps:
        action = step.action
        if action.get("kind") != "tool_call" or not action.get("tool_name"):
            continue
        result = step.tool_result or {}
        call_id = action.get("call_id") or f"{artifact.episode_id}:step:{step.index + 1}"
        actions.append(
            ReplayAction(
                tool_name=action["tool_name"],
                arguments=action.get("arguments", {}),
                call_id=call_id,
                expected_state_version=None,
                wm_ok=result.get("ok") if isinstance(result.get("ok"), bool) else None,
                wm_error_code=(result.get("error") or {}).get("code") if isinstance(result.get("error"), dict) else None,
                wm_data=result.get("data") if isinstance(result.get("data"), dict) else None,
                wm_state_after=result.get("state_after") if isinstance(result.get("state_after"), dict) else None,
            )
        )
    goals = tuple(ReplayGoal(condition.path, condition.operator, condition.value) for condition in task.success_conditions)
    forbidden_tools = tuple(
        behavior.tool_name for behavior in task.forbidden_behaviors
        if behavior.kind == "tool_call" and behavior.tool_name
    )
    unchanged_paths = tuple(
        behavior.path for behavior in task.forbidden_behaviors
        if behavior.kind == "state_change" and behavior.path
    )
    return W2REpisode(
        episode_id=f"w2r:{artifact.run_id}",
        actions=tuple(actions),
        final_state={},
        wm_success=artifact.status == "completed" and artifact.final_evaluation.success,
        real_success=real_success,
        metadata={
            "run_id": artifact.run_id,
            "policy": artifact.policy,
            "seed": artifact.seed,
            "wm_state_versions": [
                step.observation.get("metadata", {}).get("state_version")
                for step in artifact.steps
                if step.action.get("kind") == "tool_call"
            ],
        },
        goal_conditions=goals,
        initial_state=task.initial_state,
        required_tools=task.required_tools,
        required_attempted_tools=task.required_attempted_tools,
        forbidden_tools=forbidden_tools,
        unchanged_paths=unchanged_paths,
    )
