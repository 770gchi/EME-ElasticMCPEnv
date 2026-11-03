"""Training-backend adapters for verified provider-neutral trajectories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .models import TaskSpec, Trajectory, TrajectoryMessage
from .tool_schema import TOOL_SCHEMAS


class SFTExporter(Protocol):
    name: str
    version: str

    def export(self, task: TaskSpec, trajectory: Trajectory) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class GenericMessagesExporter:
    name: str = "generic_messages"
    version: str = "1"

    def export(self, task: TaskSpec, trajectory: Trajectory) -> dict[str, Any]:
        return {
            "task_id": task.task_id,
            "trajectory_id": trajectory.trajectory_id,
            "messages": trajectory.to_dict()["messages"],
            "tools": list(task.available_tools),
            "metadata": {"task_lineage": task.to_dict()["lineage"], "generator": trajectory.generator},
        }


def _json_schema(tool_name: str) -> dict[str, Any]:
    schema = TOOL_SCHEMAS[tool_name]
    properties = {
        name: {"type": "string" if kind == "string" else "number"}
        for name, kind in {**schema["required"], **schema["optional"]}.items()
    }
    return {"type": "object", "properties": properties, "required": list(schema["required"]), "additionalProperties": False}


def _openai_message(message: TrajectoryMessage) -> dict[str, Any]:
    if message.role == "assistant":
        value: dict[str, Any] = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            value["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)},
                }
                for call in message.tool_calls
            ]
        return value
    if message.role == "tool":
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "name": message.name,
            "content": json.dumps(message.content, ensure_ascii=False, sort_keys=True),
        }
    return {"role": message.role, "content": message.content}


@dataclass(frozen=True, slots=True)
class OpenAIChatExporter:
    """OpenAI-compatible chat/tool-call JSONL without requiring an SDK."""

    name: str = "openai_chat"
    version: str = "1"

    def export(self, task: TaskSpec, trajectory: Trajectory) -> dict[str, Any]:
        return {
            "messages": [_openai_message(message) for message in trajectory.messages],
            "tools": [
                {"type": "function", "function": {"name": name, "description": f"Hybrid ecommerce tool: {name}", "parameters": _json_schema(name)}}
                for name in task.available_tools
            ],
            "metadata": {
                "task_id": task.task_id,
                "trajectory_id": trajectory.trajectory_id,
                "split": task.lineage.split,
                "exporter": {"name": self.name, "version": self.version},
            },
        }


def get_exporter(name: Literal["generic_messages", "openai_chat"] | str) -> SFTExporter:
    if name == "generic_messages":
        return GenericMessagesExporter()
    if name == "openai_chat":
        return OpenAIChatExporter()
    raise ValueError(f"unknown SFT exporter: {name}")
