"""Structural and semantic validation for versioned episode traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from .delta import validate_canonical_state
from .models import TRACE_SCHEMA_VERSION, EpisodeTrace, Observation


@dataclass(frozen=True, slots=True)
class TraceValidationIssue:
    severity: Literal["error", "warning"]
    code: str
    message: str
    episode_id: str
    event_id: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TraceValidationReport:
    issues: tuple[TraceValidationIssue, ...]

    @property
    def valid(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues)

    @property
    def warning_count(self) -> int:
        return sum(issue.severity == "warning" for issue in self.issues)


def validate_episode(trace: EpisodeTrace) -> TraceValidationReport:
    issues: list[TraceValidationIssue] = []

    def add(severity: Literal["error", "warning"], code: str, message: str, event_id: str | None = None) -> None:
        issues.append(TraceValidationIssue(severity, code, message, trace.episode_id, event_id))

    if not trace.events:
        add("error", "empty_episode", "Episode contains no events")
        return TraceValidationReport(tuple(issues))

    event_ids: set[str] = set()
    actions: dict[str, str] = {}
    observations: set[str] = set()
    expected_sequences = list(range(len(trace.events)))
    actual_sequences = [event.sequence for event in trace.events]
    if actual_sequences != expected_sequences:
        add("error", "non_contiguous_sequence", f"Expected sequence {expected_sequences}, got {actual_sequences}")

    for event in trace.events:
        if event.event_id in event_ids:
            add("error", "duplicate_event_id", f"Duplicate event_id {event.event_id}", event.event_id)
        event_ids.add(event.event_id)
        if event.episode_id != trace.episode_id:
            add("error", "episode_mismatch", "Event episode_id does not match its container", event.event_id)
        if event.schema_version != TRACE_SCHEMA_VERSION:
            add("error", "unsupported_schema", f"Unsupported trace schema version {event.schema_version}", event.event_id)

        if event.kind == "action":
            if event.actor != "agent":
                add("error", "invalid_actor", "Action events must be emitted by agent", event.event_id)
            call_id, tool_name, arguments = event.content.get("call_id"), event.content.get("tool_name"), event.content.get("arguments")
            if not isinstance(call_id, str) or not call_id:
                add("error", "invalid_action", "Action requires non-empty call_id", event.event_id)
            elif call_id in actions:
                add("error", "duplicate_call_id", f"Duplicate action call_id {call_id}", event.event_id)
            else:
                actions[call_id] = event.event_id
            if not isinstance(tool_name, str) or not tool_name or not isinstance(arguments, dict):
                add("error", "invalid_action", "Action requires tool_name and arguments object", event.event_id)

        elif event.kind == "observation":
            if event.actor != "tool":
                add("error", "invalid_actor", "Observation events must be emitted by tool", event.event_id)
            try:
                observation = Observation.from_dict(event.content)
            except (KeyError, TypeError):
                add("error", "invalid_observation", "Observation requires call_id and boolean ok", event.event_id)
                continue
            if not isinstance(observation.ok, bool):
                add("error", "invalid_observation", "Observation ok must be boolean", event.event_id)
            if observation.call_id not in actions:
                add("error", "orphan_observation", f"No preceding action for {observation.call_id}", event.event_id)
            if observation.call_id in observations:
                add("error", "duplicate_observation", f"Duplicate observation for {observation.call_id}", event.event_id)
            observations.add(observation.call_id)
            if (observation.state_before is None) != (observation.state_after is None):
                add("error", "incomplete_state_pair", "state_before and state_after must appear together", event.event_id)
            elif observation.state_before is None:
                add("warning", "missing_state_pair", "Observation cannot provide transition delta", event.event_id)
            else:
                for message in [*validate_canonical_state(observation.state_before), *validate_canonical_state(observation.state_after)]:
                    add("error", "invalid_state", message, event.event_id)

    for call_id, event_id in actions.items():
        if call_id not in observations:
            add("error", "missing_observation", f"Action {call_id} has no observation", event_id)
    return TraceValidationReport(tuple(issues))


def validate_traces(traces: list[EpisodeTrace]) -> TraceValidationReport:
    return TraceValidationReport(tuple(issue for trace in traces for issue in validate_episode(trace).issues))

