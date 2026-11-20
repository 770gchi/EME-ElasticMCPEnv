"""Task truth and reward calculation, deliberately separate from trajectory verification."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.data_generation.models import TaskSpec

from .models import RewardBreakdown, RewardConfig, TaskStateEvaluation

_MISSING = object()


def _get_path(value: Any, path: str) -> Any:
    current = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


def evaluate_task_state(
    task: TaskSpec,
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
    successful_tools: tuple[str, ...],
    attempted_tools: tuple[str, ...] | None = None,
) -> TaskStateEvaluation:
    attempted = successful_tools if attempted_tools is None else attempted_tools
    satisfied = 0
    for condition in task.success_conditions:
        actual = _get_path(final_state, condition.path)
        met = (
            (condition.operator == "exists" and actual is not _MISSING)
            or (condition.operator == "absent" and actual is _MISSING)
            or (condition.operator == "equals" and actual is not _MISSING and actual == condition.value)
            or (condition.operator == "not_equals" and actual is not _MISSING and actual != condition.value)
        )
        satisfied += int(met)
    violations: list[str] = []
    for forbidden in task.forbidden_behaviors:
        if forbidden.kind == "tool_call" and forbidden.tool_name in attempted:
            violations.append(f"tool_call:{forbidden.tool_name}")
        elif forbidden.kind == "state_change" and _get_path(initial_state, forbidden.path or "") != _get_path(final_state, forbidden.path or ""):
            violations.append(f"state_change:{forbidden.path}")
    total = len(task.success_conditions)
    correctness = satisfied / total if total else 0.0
    missing_required = tuple(tool for tool in task.required_tools if tool not in successful_tools)
    missing_attempted = tuple(tool for tool in task.required_attempted_tools if tool not in attempted)
    return TaskStateEvaluation(
        correctness == 1.0 and not violations and not missing_required and not missing_attempted,
        correctness,
        satisfied,
        total,
        tuple(violations),
        missing_required,
        missing_attempted,
    )


def step_reward(
    config: RewardConfig,
    *,
    evaluation: TaskStateEvaluation,
    terminal: bool,
    invalid_call: bool,
    sandbox_call: bool,
    count_step: bool,
    new_forbidden_violations: int,
) -> RewardBreakdown:
    return RewardBreakdown(
        task_success=config.task_success if terminal and evaluation.success else 0.0,
        final_state_correctness=config.final_state_correctness * evaluation.correctness if terminal else 0.0,
        invalid_call_penalty=config.invalid_call_penalty if invalid_call else 0.0,
        sandbox_cost=config.sandbox_call_cost if sandbox_call else 0.0,
        unnecessary_step_penalty=config.unnecessary_step_penalty if count_step else 0.0,
        exploit_penalty=config.exploit_penalty * new_forbidden_violations,
    )
