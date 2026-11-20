"""Executable verification for TaskSpec and provider-neutral trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Literal

from hybrid_mcp_rl.service import HybridEnvironment
from hybrid_mcp_rl.traces.delta import validate_canonical_state

from .models import TASK_SCHEMA_VERSION, TRAJECTORY_SCHEMA_VERSION, TaskSpec, Trajectory
from .tool_schema import TOOL_SCHEMAS, validate_tool_arguments


@dataclass(frozen=True, slots=True)
class VerificationIssue:
    category: Literal["task_schema", "trajectory_schema", "tool_schema", "state_change", "task_success", "forbidden_behavior", "termination", "observation_mismatch"]
    code: str
    message: str
    message_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VerificationReport:
    task_id: str
    trajectory_id: str
    passed: bool
    issues: tuple[VerificationIssue, ...]
    tool_calls: int
    final_state: dict[str, Any]
    environment: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_MISSING = object()


def get_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def validate_task(task: TaskSpec) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    add = lambda code, message: issues.append(VerificationIssue("task_schema", code, message))
    if task.schema_version != TASK_SCHEMA_VERSION:
        add("unsupported_schema", f"unsupported task schema {task.schema_version}")
    if not task.task_id or not task.user_request.strip():
        add("missing_identity", "task_id and user_request are required")
    if task.max_steps <= 0:
        add("invalid_max_steps", "max_steps must be positive")
    for error in validate_canonical_state(task.initial_state):
        add("invalid_initial_state", error)
    unknown = sorted(set(task.available_tools) - set(TOOL_SCHEMAS))
    if unknown:
        add("unknown_available_tools", f"unknown tools: {unknown}")
    unknown_required = sorted(set(task.required_tools) - set(task.available_tools))
    if unknown_required:
        add("unknown_required_tools", f"required tools are unavailable: {unknown_required}")
    unknown_attempted = sorted(set(task.required_attempted_tools) - set(task.available_tools))
    if unknown_attempted:
        add("unknown_required_attempted_tools", f"required attempted tools are unavailable: {unknown_attempted}")
    if not task.success_conditions:
        add("missing_success_conditions", "at least one success condition is required")
    for condition in task.success_conditions:
        if not condition.path or condition.operator not in {"equals", "not_equals", "exists", "absent"}:
            add("invalid_success_condition", f"invalid condition for {condition.path!r}")
    for forbidden in task.forbidden_behaviors:
        if forbidden.kind == "tool_call" and not forbidden.tool_name:
            add("invalid_forbidden_behavior", "tool_call prohibition requires tool_name")
        if forbidden.kind == "state_change" and not forbidden.path:
            add("invalid_forbidden_behavior", "state_change prohibition requires path")
    return issues


def _condition_met(state: dict[str, Any], path: str, operator: str, expected: Any) -> bool:
    actual = get_path(state, path)
    if operator == "exists":
        return actual is not _MISSING
    if operator == "absent":
        return actual is _MISSING
    if operator == "equals":
        return actual is not _MISSING and actual == expected
    return actual is not _MISSING and actual != expected


def verify_trajectory(
    task: TaskSpec,
    trajectory: Trajectory,
    environment_factory: Callable[[dict[str, Any]], HybridEnvironment] | None = None,
) -> VerificationReport:
    issues = validate_task(task)
    if trajectory.schema_version != TRAJECTORY_SCHEMA_VERSION:
        issues.append(VerificationIssue("trajectory_schema", "unsupported_schema", f"unsupported trajectory schema {trajectory.schema_version}"))
    if trajectory.task_id != task.task_id:
        issues.append(VerificationIssue("trajectory_schema", "task_mismatch", "trajectory task_id does not match TaskSpec"))

    env = (environment_factory or (lambda state: HybridEnvironment(seed_state=state)))(task.initial_state)
    episode_id = f"verify:{task.task_id}"
    initial = env.reset(episode_id)
    pending: dict[str, tuple[dict[str, Any], int]] = {}
    seen_call_ids: set[str] = set()
    called_tools: list[str] = []
    successful_tools: list[str] = []
    call_count = 0

    if not trajectory.messages or trajectory.messages[0].role != "user" or trajectory.messages[0].content != task.user_request:
        issues.append(VerificationIssue("trajectory_schema", "invalid_opening", "trajectory must start with the exact task user request", 0))

    for index, message in enumerate(trajectory.messages):
        if message.role == "assistant":
            for call in message.tool_calls:
                call_count += 1
                if call.call_id in seen_call_ids:
                    issues.append(VerificationIssue("tool_schema", "duplicate_call_id", f"duplicate call_id {call.call_id}", index))
                    continue
                seen_call_ids.add(call.call_id)
                if call.name not in task.available_tools:
                    issues.append(VerificationIssue("tool_schema", "tool_not_available", f"tool {call.name} is not available", index))
                    continue
                arg_errors = validate_tool_arguments(call.name, call.arguments)
                for error in arg_errors:
                    issues.append(VerificationIssue("tool_schema", "invalid_arguments", error, index))
                if arg_errors:
                    continue
                called_tools.append(call.name)
                result = env.call(call.name, call.arguments, episode_id, call.call_id)
                if result.ok:
                    successful_tools.append(call.name)
                pending[call.call_id] = (result.to_dict(), index)
        elif message.role == "tool":
            if not message.tool_call_id or message.tool_call_id not in pending:
                issues.append(VerificationIssue("trajectory_schema", "orphan_tool_result", "tool result has no executable preceding call", index))
                continue
            actual, _ = pending.pop(message.tool_call_id)
            if message.name != actual["tool_name"]:
                issues.append(VerificationIssue("observation_mismatch", "tool_name_mismatch", "recorded tool name differs from execution", index))
            recorded = message.content
            keys = ("ok", "executor_type", "data", "error", "transitions", "state_version_before", "state_version_after")
            if not isinstance(recorded, dict) or any(recorded.get(key) != actual.get(key) for key in keys):
                issues.append(VerificationIssue("observation_mismatch", "result_mismatch", "recorded observation differs from reference execution", index))

    if pending:
        issues.append(VerificationIssue("trajectory_schema", "missing_tool_results", f"missing results for {sorted(pending)}"))
    for required_tool in task.required_tools:
        if required_tool not in successful_tools:
            issues.append(VerificationIssue("task_success", "missing_required_tool", f"required tool did not execute successfully: {required_tool}"))
    for required_tool in task.required_attempted_tools:
        if required_tool not in called_tools:
            issues.append(VerificationIssue("task_success", "missing_required_attempted_tool", f"required tool was not attempted: {required_tool}"))
    if call_count > task.max_steps:
        issues.append(VerificationIssue("termination", "max_steps_exceeded", f"used {call_count} tool calls; maximum is {task.max_steps}"))
    if not trajectory.messages or trajectory.messages[-1].role != "assistant" or trajectory.messages[-1].tool_calls or not isinstance(trajectory.messages[-1].content, str) or not trajectory.messages[-1].content.strip():
        issues.append(VerificationIssue("termination", "missing_final_answer", "trajectory must terminate with a non-empty assistant answer"))

    final_state = env.store.snapshot(episode_id)
    for forbidden in task.forbidden_behaviors:
        if forbidden.kind == "tool_call" and forbidden.tool_name in called_tools:
            issues.append(VerificationIssue("forbidden_behavior", "forbidden_tool_call", f"called forbidden tool {forbidden.tool_name}"))
        elif forbidden.kind == "state_change" and get_path(initial, forbidden.path or "") != get_path(final_state, forbidden.path or ""):
            issues.append(VerificationIssue("forbidden_behavior", "forbidden_state_change", f"changed protected path {forbidden.path}"))
    for condition in task.success_conditions:
        if not _condition_met(final_state, condition.path, condition.operator, condition.value):
            issues.append(VerificationIssue("task_success", "condition_failed", f"success condition failed: {condition.path} {condition.operator}"))

    capabilities = env.capabilities()
    environment = {
        "environment_schema_version": capabilities["environment_schema_version"],
        "state_schema_version": capabilities["state_schema_version"],
        "worldbook_version": env.simulator.worldbook_version,
        "worldbook_hash": env.simulator.worldbook_hash,
        "router_version": env.router.version,
    }
    report = VerificationReport(task.task_id, trajectory.trajectory_id, not issues, tuple(issues), call_count, final_state, environment)
    env.close()
    return report
