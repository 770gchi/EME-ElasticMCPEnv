"""Canonical task-time schemas for the MCP tools exposed by this project."""

from __future__ import annotations

from typing import Any

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_order": {"required": {"order_id": "string"}, "optional": {}},
    "create_refund": {"required": {"order_id": "string", "reason": "string"}, "optional": {}},
    "change_address": {"required": {"order_id": "string", "new_address": "string"}, "optional": {}},
    "send_coupon": {"required": {"user_id": "string", "amount": "number"}, "optional": {}},
}


def validate_tool_arguments(tool_name: str, arguments: Any) -> list[str]:
    if tool_name not in TOOL_SCHEMAS:
        return [f"unknown tool: {tool_name}"]
    if not isinstance(arguments, dict):
        return ["arguments must be an object"]
    schema = TOOL_SCHEMAS[tool_name]
    errors: list[str] = []
    allowed = set(schema["required"]) | set(schema["optional"])
    for key in sorted(set(arguments) - allowed):
        errors.append(f"unexpected argument: {key}")
    for key, expected in schema["required"].items():
        if key not in arguments:
            errors.append(f"missing required argument: {key}")
            continue
        value = arguments[key]
        valid = (expected == "string" and isinstance(value, str)) or (
            expected == "number" and isinstance(value, (int, float)) and not isinstance(value, bool)
        )
        if not valid:
            errors.append(f"argument {key} must be {expected}")
    return errors
