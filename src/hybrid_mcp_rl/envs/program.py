"""Deterministic ecommerce tool executor."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.common.executors import ExecutorCapabilities, ExecutorHealth
from hybrid_mcp_rl.common.models import ToolCall, ToolResult, error_result
from .store import EpisodeStore


class ProgramExecutor:
    executor_type = "program"
    tools = {"get_order", "change_address", "send_coupon"}

    def __init__(self, store: EpisodeStore) -> None:
        self.store = store

    def can_handle(self, tool_name: str) -> bool:
        return tool_name in self.tools

    def supports(self, call: ToolCall) -> bool:
        return self.can_handle(call.tool_name)

    def preview(self, call: ToolCall) -> ToolResult | None:
        return None

    def capabilities(self) -> ExecutorCapabilities:
        return ExecutorCapabilities("program", "1", tuple(sorted(self.tools)), False, True, "episode")

    def health(self) -> ExecutorHealth:
        try:
            self.store.connection.execute("SELECT 1").fetchone()
        except Exception as exc:  # pragma: no cover - database driver failure
            return ExecutorHealth(False, f"SQLite unavailable: {exc}")
        return ExecutorHealth(True, "SQLite connection available")

    def execute(self, call: ToolCall) -> ToolResult:
        handler = getattr(self, f"_{call.tool_name}", None)
        if handler is None:
            return error_result(call, "program", "unsupported_tool", f"Program executor does not implement {call.tool_name}")
        return handler(call)

    def _get_order(self, call: ToolCall) -> ToolResult:
        order_id = call.arguments.get("order_id")
        if not isinstance(order_id, str) or not order_id:
            return error_result(call, "program", "invalid_arguments", "order_id must be a non-empty string")
        order = self.store.get_order(call.episode_id, order_id)
        if order is None:
            return error_result(call, "program", "not_found", f"Order {order_id} was not found")
        return self._success(call, {"order": order}, "program:get_order")

    def _change_address(self, call: ToolCall) -> ToolResult:
        order_id, address = call.arguments.get("order_id"), call.arguments.get("new_address")
        if not isinstance(address, str) or len(address.strip()) < 5 or not isinstance(order_id, str):
            return error_result(call, "program", "invalid_arguments", "order_id and a valid new_address are required")
        order = self.store.get_order(call.episode_id, order_id)
        if order is None:
            return error_result(call, "program", "not_found", f"Order {order_id} was not found")
        if order["status"] not in {"pending", "processing"}:
            return error_result(call, "program", "invalid_order_state", "Address can only be changed before shipment")
        transitions = self.store.update_address(call.episode_id, order_id, address.strip())
        return self._success(call, {"order_id": order_id, "new_address": address.strip()}, "program:address_policy_v1", transitions)

    def _send_coupon(self, call: ToolCall) -> ToolResult:
        user_id, amount = call.arguments.get("user_id"), call.arguments.get("amount")
        if not isinstance(user_id, str) or isinstance(amount, bool) or not isinstance(amount, (int, float)):
            return error_result(call, "program", "invalid_arguments", "user_id and numeric amount are required")
        if not 0 < float(amount) <= 50:
            return error_result(call, "program", "permission_denied", "Coupon amount must be between 0 and 50")
        if self.store.get_user(call.episode_id, user_id) is None:
            return error_result(call, "program", "not_found", f"User {user_id} was not found")
        if call.call_id is None:
            return error_result(call, "program", "missing_call_id", "Mutating calls require a call_id")
        transitions = self.store.add_coupon(call.episode_id, user_id, float(amount), call.call_id)
        return self._success(call, {"user_id": user_id, "amount": float(amount)}, "program:coupon_limit_v1", transitions)

    @staticmethod
    def _success(call: ToolCall, data: dict[str, Any], provenance: str, transitions: list[Any] | None = None) -> ToolResult:
        return ToolResult(
            True,
            call.tool_name,
            call.episode_id,
            "program",
            data=data,
            provenance=[provenance],
            confidence=1.0,
            call_id=call.call_id,
            transitions=[transition.to_dict() for transition in transitions or []],
        )

