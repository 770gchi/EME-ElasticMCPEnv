"""Versioned, provider-neutral task and trajectory contracts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TASK_SCHEMA_VERSION = 1
TRAJECTORY_SCHEMA_VERSION = 1


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class StateCondition:
    path: str
    operator: Literal["equals", "not_equals", "exists", "absent"] = "equals"
    value: Any = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StateCondition":
        return cls(value["path"], value.get("operator", "equals"), value.get("value"))


@dataclass(frozen=True, slots=True)
class ForbiddenBehavior:
    kind: Literal["tool_call", "state_change"]
    tool_name: str | None = None
    path: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ForbiddenBehavior":
        return cls(value["kind"], value.get("tool_name"), value.get("path"))


@dataclass(frozen=True, slots=True)
class TaskLineage:
    source_type: Literal["state_template", "trace", "hard_slice"]
    source_ids: tuple[str, ...]
    generator: str
    generator_version: str
    seed: int
    split: Literal["train", "validation", "test"]
    state_template_id: str
    rule_template_id: str
    expression_family: str
    environment_schema_version: int = 1
    state_schema_version: int = 3
    worldbook_version: str = "1"
    provider: str = "deterministic"
    provider_version: str = "builtin-v1"

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TaskLineage":
        value = dict(value)
        value["source_ids"] = tuple(value.get("source_ids", ()))
        return cls(**value)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    task_id: str
    domain: str
    initial_state: dict[str, Any]
    user_request: str
    available_tools: tuple[str, ...]
    success_conditions: tuple[StateCondition, ...]
    forbidden_behaviors: tuple[ForbiddenBehavior, ...]
    max_steps: int
    lineage: TaskLineage
    required_tools: tuple[str, ...] = ()
    required_attempted_tools: tuple[str, ...] = ()
    schema_version: int = TASK_SCHEMA_VERSION
    tags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if not self.required_attempted_tools:
            value.pop("required_attempted_tools")
        return _json_compatible(value)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TaskSpec":
        return cls(
            task_id=value["task_id"],
            domain=value["domain"],
            initial_state=value["initial_state"],
            user_request=value["user_request"],
            available_tools=tuple(value["available_tools"]),
            success_conditions=tuple(StateCondition.from_dict(item) for item in value["success_conditions"]),
            forbidden_behaviors=tuple(ForbiddenBehavior.from_dict(item) for item in value.get("forbidden_behaviors", ())),
            max_steps=value["max_steps"],
            lineage=TaskLineage.from_dict(value["lineage"]),
            required_tools=tuple(value.get("required_tools", ())),
            required_attempted_tools=tuple(value.get("required_attempted_tools", ())),
            schema_version=value.get("schema_version", TASK_SCHEMA_VERSION),
            tags=tuple(value.get("tags", ())),
        )


@dataclass(frozen=True, slots=True)
class TrajectoryToolCall:
    call_id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrajectoryToolCall":
        return cls(value["call_id"], value["name"], value["arguments"])


@dataclass(frozen=True, slots=True)
class TrajectoryMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str | dict[str, Any] | None = None
    tool_calls: tuple[TrajectoryToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TrajectoryMessage":
        return cls(
            role=value["role"],
            content=value.get("content"),
            tool_calls=tuple(TrajectoryToolCall.from_dict(item) for item in value.get("tool_calls", ())),
            tool_call_id=value.get("tool_call_id"),
            name=value.get("name"),
        )


@dataclass(frozen=True, slots=True)
class Trajectory:
    trajectory_id: str
    task_id: str
    messages: tuple[TrajectoryMessage, ...]
    generator: dict[str, Any]
    schema_version: int = TRAJECTORY_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Trajectory":
        return cls(
            trajectory_id=value["trajectory_id"],
            task_id=value["task_id"],
            messages=tuple(TrajectoryMessage.from_dict(item) for item in value["messages"]),
            generator=value.get("generator", {}),
            schema_version=value.get("schema_version", TRAJECTORY_SCHEMA_VERSION),
        )
