"""Dependency-free versioned contracts for action-observation traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TRACE_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class Observation:
    call_id: str
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    state_before: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Observation":
        return cls(
            call_id=value["call_id"],
            ok=value["ok"],
            data=value.get("data", {}),
            error=value.get("error"),
            state_before=value.get("state_before"),
            state_after=value.get("state_after"),
            metadata=value.get("metadata", {}),
        )


@dataclass(frozen=True, slots=True)
class TraceEvent:
    event_id: str
    episode_id: str
    sequence: int
    actor: Literal["agent", "tool", "environment"]
    kind: Literal["action", "observation", "state"]
    content: dict[str, Any]
    evidence_id: str | None = None
    timestamp: str | None = None
    schema_version: int = TRACE_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TraceEvent":
        return cls(
            event_id=value["event_id"],
            episode_id=value["episode_id"],
            sequence=value["sequence"],
            actor=value["actor"],
            kind=value["kind"],
            content=value["content"],
            evidence_id=value.get("evidence_id"),
            timestamp=value.get("timestamp"),
            schema_version=value.get("schema_version", TRACE_SCHEMA_VERSION),
        )

    @classmethod
    def action(
        cls,
        *,
        event_id: str,
        episode_id: str,
        sequence: int,
        call_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        evidence_id: str | None = None,
    ) -> "TraceEvent":
        return cls(event_id, episode_id, sequence, "agent", "action", {"call_id": call_id, "tool_name": tool_name, "arguments": arguments}, evidence_id)

    @classmethod
    def observation(
        cls,
        *,
        event_id: str,
        episode_id: str,
        sequence: int,
        observation: Observation,
        evidence_id: str | None = None,
    ) -> "TraceEvent":
        return cls(event_id, episode_id, sequence, "tool", "observation", observation.to_dict(), evidence_id)


@dataclass(frozen=True, slots=True)
class EpisodeTrace:
    episode_id: str
    events: tuple[TraceEvent, ...]

    def evidence_ids(self) -> set[str]:
        return {event.evidence_id for event in self.events if event.evidence_id}

