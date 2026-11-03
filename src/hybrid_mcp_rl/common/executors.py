"""Uniform contract implemented by program, simulator, and sandbox executors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Protocol, runtime_checkable

from .models import ExecutorType, ToolCall, ToolResult


@dataclass(frozen=True, slots=True)
class ExecutorCapabilities:
    executor_type: ExecutorType
    version: str
    tools: tuple[str, ...]
    supports_preview: bool
    stateful: bool
    isolation: Literal["episode", "reference", "none"]

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["tools"] = list(self.tools)
        return value


@dataclass(frozen=True, slots=True)
class ExecutorHealth:
    healthy: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@runtime_checkable
class HybridExecutor(Protocol):
    executor_type: ExecutorType

    def supports(self, call: ToolCall) -> bool: ...

    def preview(self, call: ToolCall) -> ToolResult | None: ...

    def execute(self, call: ToolCall) -> ToolResult: ...

    def capabilities(self) -> ExecutorCapabilities: ...

    def health(self) -> ExecutorHealth: ...

