"""Shared immutable-ish data contracts used across environment layers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ExecutorType = Literal["program", "simulator", "sandbox"]


@dataclass(slots=True)
class StateTransition:
    """Canonical, replayable change to one domain entity."""

    entity_type: Literal["order", "user", "refund", "coupon_ledger"]
    entity_id: str
    operation: Literal["create", "update", "delete"]
    before: dict[str, Any] | None
    after: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "StateTransition":
        return cls(**value)


@dataclass(slots=True)
class ToolCall:
    tool_name: str
    arguments: dict[str, Any]
    episode_id: str
    call_id: str | None = None
    expected_state_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolResult:
    ok: bool
    tool_name: str
    episode_id: str
    executor_type: ExecutorType
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    provenance: list[str] = field(default_factory=list)
    confidence: float = 1.0
    needs_calibration: bool = False
    call_id: str | None = None
    transitions: list[dict[str, Any]] = field(default_factory=list)
    idempotent_replay: bool = False
    state_version_before: int | None = None
    state_version_after: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ToolResult":
        return cls(**value)


@dataclass(slots=True)
class RouteDecision:
    candidates: list[str]
    selected: ExecutorType
    reason: str
    confidence: float
    estimated_cost: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def error_result(
    call: ToolCall,
    executor: ExecutorType,
    code: str,
    message: str,
    *,
    confidence: float = 1.0,
    provenance: list[str] | None = None,
    needs_calibration: bool = False,
) -> ToolResult:
    return ToolResult(
        ok=False,
        tool_name=call.tool_name,
        episode_id=call.episode_id,
        executor_type=executor,
        error={"code": code, "message": message},
        provenance=provenance or [],
        confidence=confidence,
        needs_calibration=needs_calibration,
        call_id=call.call_id,
    )

