"""Stable prompt construction; prompts contain no credentials or provider settings."""

from __future__ import annotations

import json

from .models import TaskSpec
from .tool_schema import TOOL_SCHEMAS

PROMPT_VERSION = "task-trajectory-v1"


def build_candidate_prompt(source_task: TaskSpec) -> str:
    contract = {
        "task": "A complete TaskSpec object compatible with the source split and isolated entity IDs.",
        "tool_calls": [{"name": "one available tool name", "arguments": {"argument": "value"}}],
    }
    return "\n".join(
        (
            f"PROMPT_VERSION={PROMPT_VERSION}",
            "Generate exactly one executable ecommerce task/trajectory candidate.",
            "Return one JSON object only. Do not use Markdown fences or add prose.",
            "Use only the supplied tools. Preserve the source task split and initial-state entity namespace.",
            "Create a new task_id beginning with the exact source task_id plus '-deepseek-' and a unique suffix.",
            "Materially paraphrase the user_request; copying the source request is invalid.",
            "Give state_template_id, rule_template_id, and expression_family new provider-specific IDs within the same split.",
            "Return only the minimal ordered tool-call plan. Never invent tool observations; the reference environment executes the plan.",
            "The plan must satisfy every success condition without violating forbidden behavior or max_steps.",
            "OUTPUT_CONTRACT=" + json.dumps(contract, sort_keys=True),
            "TOOL_SCHEMAS=" + json.dumps(TOOL_SCHEMAS, sort_keys=True),
            "SOURCE_TASK=" + json.dumps(source_task.to_dict(), ensure_ascii=False, sort_keys=True),
        )
    )


def build_repair_prompt(original_prompt: str, invalid_response_hash: str, error: str) -> str:
    return "\n".join(
        (
            f"PROMPT_VERSION={PROMPT_VERSION}:repair",
            "Repair the previous response and return one valid JSON object only.",
            f"INVALID_RESPONSE_SHA256={invalid_response_hash}",
            f"VALIDATION_ERROR={error}",
            original_prompt,
        )
    )
