"""JSONL loading plus compatibility adaptation for the MVP legacy trace format."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .models import EpisodeTrace, Observation, TraceEvent


def _legacy_events(value: dict[str, Any]) -> tuple[TraceEvent, TraceEvent]:
    trace_id = str(value["trace_id"])
    episode_id = str(value["episode_id"])
    call_id = trace_id
    action = TraceEvent.action(
        event_id=f"{trace_id}:action",
        episode_id=episode_id,
        sequence=0,
        call_id=call_id,
        tool_name=value["tool"],
        arguments=value.get("arguments", {}),
        evidence_id=trace_id,
    )
    observation = TraceEvent.observation(
        event_id=f"{trace_id}:observation",
        episode_id=episode_id,
        sequence=1,
        observation=Observation(
            call_id=call_id,
            ok=value.get("error") is None,
            data=value.get("outcome", {}),
            error=value.get("error"),
            metadata={"legacy_state": value.get("state", {}), "adapted_from": "legacy_call_record_v0"},
        ),
        evidence_id=trace_id,
    )
    return action, observation


def load_jsonl(path: str | Path) -> list[EpisodeTrace]:
    grouped: dict[str, list[TraceEvent]] = defaultdict(list)
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
            try:
                events = (TraceEvent.from_dict(value),) if "kind" in value else _legacy_events(value)
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Invalid trace record on line {line_number}: missing or invalid {exc}") from exc
            for event in events:
                grouped[event.episode_id].append(event)
    return [EpisodeTrace(episode_id, tuple(sorted(events, key=lambda event: event.sequence))) for episode_id, events in sorted(grouped.items())]


def write_jsonl(traces: list[EpisodeTrace], path: str | Path) -> Path:
    """Atomically write canonical events in deterministic episode/sequence order."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for trace in sorted(traces, key=lambda item: item.episode_id):
        for event in sorted(trace.events, key=lambda item: item.sequence):
            lines.append(json.dumps(event.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.writelines(lines)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return destination

