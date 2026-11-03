"""Strict candidate parsing with limited tolerance for fenced model output."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .models import TaskSpec, Trajectory


class CandidateParseError(ValueError):
    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True, slots=True)
class CandidateBundle:
    task: TaskSpec
    trajectory: Trajectory | None = None
    tool_calls: tuple[tuple[str, dict[str, Any]], ...] = ()


def _extract_object(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1])
            if stripped.lstrip().startswith("json"):
                stripped = stripped.lstrip()[4:].lstrip()
    start = stripped.find("{")
    if start < 0:
        raise CandidateParseError("invalid_json", "provider response contains no JSON object")
    try:
        value, end = json.JSONDecoder().raw_decode(stripped[start:])
    except json.JSONDecodeError as exc:
        raise CandidateParseError("invalid_json", f"invalid JSON: {exc.msg}") from exc
    if stripped[start + end :].strip():
        raise CandidateParseError("trailing_content", "provider response contains content after the JSON object")
    if not isinstance(value, dict):
        raise CandidateParseError("invalid_shape", "candidate root must be an object")
    return value


def parse_candidate(text: str) -> CandidateBundle:
    value = _extract_object(text)
    if set(value) not in ({"task", "trajectory"}, {"task", "tool_calls"}):
        raise CandidateParseError("invalid_shape", "candidate must contain task plus trajectory or tool_calls")
    try:
        task = TaskSpec.from_dict(value["task"])
        if "trajectory" in value:
            return CandidateBundle(task, Trajectory.from_dict(value["trajectory"]))
        raw_calls = value["tool_calls"]
        if not isinstance(raw_calls, list):
            raise TypeError("tool_calls must be a list")
        calls: list[tuple[str, dict[str, Any]]] = []
        for call in raw_calls:
            if not isinstance(call, dict) or set(call) != {"name", "arguments"} or not isinstance(call["name"], str) or not isinstance(call["arguments"], dict):
                raise TypeError("each tool call requires name and arguments")
            calls.append((call["name"], call["arguments"]))
        return CandidateBundle(task, tool_calls=tuple(calls))
    except (KeyError, TypeError, ValueError) as exc:
        raise CandidateParseError("schema_error", f"candidate schema error: {exc}") from exc
