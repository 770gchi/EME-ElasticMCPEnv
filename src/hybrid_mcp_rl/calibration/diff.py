"""Field-level response and semantic entity-transition comparison."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.common.models import ToolResult
from hybrid_mcp_rl.traces.delta import extract_transitions

IGNORED_SEMANTIC_FIELDS = {"version", "executor_type"}


def response_diff(expected: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    missing = {key: expected[key] for key in sorted(expected.keys() - actual.keys())}
    unexpected = {key: actual[key] for key in sorted(actual.keys() - expected.keys())}
    changed = {
        key: {"simulator": expected[key], "sandbox": actual[key]}
        for key in sorted(expected.keys() & actual.keys())
        if expected[key] != actual[key]
    }
    return {"missing_from_sandbox": missing, "unexpected_from_sandbox": unexpected, "changed": changed}


def _semantic(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _semantic(item) for key, item in value.items() if key not in IGNORED_SEMANTIC_FIELDS}
    if isinstance(value, list):
        return [_semantic(item) for item in value]
    return value


def _result_transitions(result: ToolResult | None) -> list[dict[str, Any]]:
    if result is None:
        return []
    if result.transitions:
        return result.transitions
    if result.state_before is not None and result.state_after is not None:
        return [transition.to_dict() for transition in extract_transitions(result.state_before, result.state_after)]
    return []


def transition_diff(candidate: ToolResult | None, sandbox: ToolResult) -> dict[str, Any]:
    proposed = {(item["entity_type"], item["entity_id"]): item for item in _result_transitions(candidate)}
    observed = {(item["entity_type"], item["entity_id"]): item for item in _result_transitions(sandbox)}
    missing = [_semantic(proposed[key]) for key in sorted(proposed.keys() - observed.keys())]
    unexpected = [_semantic(observed[key]) for key in sorted(observed.keys() - proposed.keys())]
    changed = [
        {"entity_type": key[0], "entity_id": key[1], "simulator": _semantic(proposed[key]), "sandbox": _semantic(observed[key])}
        for key in sorted(proposed.keys() & observed.keys())
        if _semantic(proposed[key]) != _semantic(observed[key])
    ]
    return {"missing_from_sandbox": missing, "unexpected_from_sandbox": unexpected, "changed": changed}


def has_diff(value: dict[str, Any]) -> bool:
    return any(bool(item) for item in value.values())

