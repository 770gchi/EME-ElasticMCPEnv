"""Replaceable sandbox backends, independent from routing and resilience policy."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from hybrid_mcp_rl.common.executors import ExecutorHealth
from hybrid_mcp_rl.common.models import ToolCall, ToolResult, error_result
from hybrid_mcp_rl.envs.store import EpisodeStore


@runtime_checkable
class SandboxAdapter(Protocol):
    name: str
    version: str
    tools: tuple[str, ...]

    def supports(self, call: ToolCall) -> bool: ...

    def is_retry_safe(self, call: ToolCall) -> bool: ...

    def execute(self, call: ToolCall) -> ToolResult: ...

    def health(self) -> ExecutorHealth: ...


class LocalReferenceAdapter:
    """Strict local reference policy; never imports simulator/worldbook rules."""

    name = "local_reference"
    version = "1"
    tools = ("create_refund",)

    def __init__(self, store: EpisodeStore, max_refund: float = 300.0, max_days: int = 30) -> None:
        self.store, self.max_refund, self.max_days = store, max_refund, max_days

    def supports(self, call: ToolCall) -> bool:
        return call.tool_name == "create_refund"

    def is_retry_safe(self, call: ToolCall) -> bool:
        # The local mutation is transactional, but create_refund itself is not a
        # replay API inside one execute attempt. It therefore needs no retry.
        return False

    def health(self) -> ExecutorHealth:
        return ExecutorHealth(True, "Local reference policy available")

    def execute(self, call: ToolCall) -> ToolResult:
        if not self.supports(call):
            return error_result(call, "sandbox", "unsupported_tool", f"Sandbox does not implement {call.tool_name}", provenance=["sandbox:reference_policy_v1"])
        order_id, reason = call.arguments.get("order_id"), call.arguments.get("reason")
        if not isinstance(order_id, str) or not isinstance(reason, str) or not reason.strip():
            return error_result(call, "sandbox", "invalid_arguments", "order_id and reason are required", provenance=["sandbox:reference_policy_v1"])
        order = self.store.get_order(call.episode_id, order_id)
        if order is None:
            return error_result(call, "sandbox", "not_found", f"Order {order_id} was not found", provenance=["sandbox:reference_policy_v1"])
        if order["refunded"]:
            return error_result(call, "sandbox", "already_refunded", "Order has already been refunded", provenance=["sandbox:reference_policy_v1"])
        if order["status"] != "delivered":
            return error_result(call, "sandbox", "ineligible_status", "Only delivered orders are refundable", provenance=["sandbox:reference_policy_v1"])
        if order["days_since_delivery"] is None or order["days_since_delivery"] > self.max_days:
            return error_result(call, "sandbox", "refund_window_expired", f"Refund window is {self.max_days} days", provenance=["sandbox:reference_policy_v1"])
        if order["total"] > self.max_refund:
            return error_result(call, "sandbox", "manual_review_required", "Refund exceeds sandbox auto-approval limit", provenance=["sandbox:reference_policy_v1"])
        if call.call_id is None:
            return error_result(call, "sandbox", "missing_call_id", "Mutating calls require a call_id", provenance=["sandbox:reference_policy_v1"])
        transitions = self.store.create_refund(call.episode_id, order_id, reason, call.call_id, "sandbox")
        return ToolResult(
            True,
            call.tool_name,
            call.episode_id,
            "sandbox",
            data={"order_id": order_id, "amount": order["total"], "reason": reason, "status": "approved"},
            provenance=["sandbox:reference_policy_v1"],
            confidence=1.0,
            call_id=call.call_id,
            transitions=[transition.to_dict() for transition in transitions],
        )

