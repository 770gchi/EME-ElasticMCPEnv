"""Evidence-bound rule simulator; unsupported cases explicitly calibrate."""

from __future__ import annotations

import json
import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Any

from hybrid_mcp_rl.common.executors import ExecutorCapabilities, ExecutorHealth
from hybrid_mcp_rl.common.models import ToolCall, ToolResult, error_result
from hybrid_mcp_rl.envs.store import EpisodeStore
from .models import WorldbookRule


class WorldbookSimulator:
    executor_type = "simulator"

    def __init__(self, store: EpisodeStore, worldbook_path: str | Path, min_confidence: float = 0.8) -> None:
        self.store = store
        self.min_confidence = min_confidence
        raw_worldbook = Path(worldbook_path).read_text(encoding="utf-8")
        document = json.loads(raw_worldbook)
        self.worldbook_version = str(document.get("version", document.get("manifest", {}).get("content_hash", "unknown")))
        self.worldbook_hash = hashlib.sha256(raw_worldbook.encode()).hexdigest()
        self.rules = [WorldbookRule.from_dict(item) for item in document["rules"]]

    def supports(self, call: ToolCall) -> bool:
        return call.tool_name == "create_refund"

    def preview(self, call: ToolCall) -> ToolResult | None:
        return self.candidate(call)

    def capabilities(self) -> ExecutorCapabilities:
        return ExecutorCapabilities("simulator", "1", ("create_refund",), True, True, "episode")

    def health(self) -> ExecutorHealth:
        return ExecutorHealth(bool(self.rules), f"Loaded {len(self.rules)} worldbook rules")

    def candidate(self, call: ToolCall) -> ToolResult:
        if call.tool_name != "create_refund":
            return error_result(call, "simulator", "unsupported_tool", "No worldbook rule for this tool", confidence=0.0, needs_calibration=True)
        order_id = call.arguments.get("order_id")
        reason = call.arguments.get("reason")
        if not isinstance(order_id, str) or not isinstance(reason, str) or not reason.strip():
            return error_result(call, "simulator", "invalid_arguments", "order_id and reason are required", confidence=1.0)
        order = self.store.get_order(call.episode_id, order_id)
        if order is None:
            return error_result(call, "simulator", "not_found", f"Order {order_id} was not found", confidence=1.0)
        if order["refunded"]:
            return error_result(call, "simulator", "already_refunded", "Order has already been refunded", confidence=1.0)
        matches = [rule for rule in self.rules if rule.tool == call.tool_name and rule.matches(order)]
        if not matches:
            return error_result(call, "simulator", "needs_calibration", "No evidence-backed rule covers this state", confidence=0.0, needs_calibration=True)
        best = max(matches, key=lambda rule: rule.confidence)
        if best.confidence < self.min_confidence:
            return error_result(call, "simulator", "needs_calibration", "Matching rule confidence is below threshold", confidence=best.confidence, provenance=list(best.evidence_ids), needs_calibration=True)
        data = dict(best.response_template)
        data.update({"order_id": order_id, "amount": order["total"], "reason": reason})
        state_before = self.store.snapshot(call.episode_id)
        state_after = deepcopy(state_before)
        predicted_order = state_after["orders"][order_id]
        predicted_order.update(best.state_effect)
        if best.state_effect.get("refunded") and call.call_id:
            predicted_order["version"] = int(predicted_order.get("version", 0)) + 1
            state_after["refunds"][call.call_id] = {
                "refund_id": call.call_id,
                "order_id": order_id,
                "amount": order["total"],
                "reason": reason,
                "executor_type": "simulator",
                "call_id": call.call_id,
            }
        return ToolResult(
            True,
            call.tool_name,
            call.episode_id,
            "simulator",
            data=data,
            state_before=state_before,
            state_after=state_after,
            provenance=[f"worldbook:{best.rule_id}", *best.evidence_ids],
            confidence=best.confidence,
            call_id=call.call_id,
        )

    def execute(self, call: ToolCall) -> ToolResult:
        result = self.candidate(call)
        if result.ok:
            if call.call_id is None:
                return error_result(call, "simulator", "missing_call_id", "Mutating calls require a call_id")
            transitions = self.store.create_refund(
                call.episode_id,
                call.arguments["order_id"],
                call.arguments["reason"],
                call.call_id,
                "simulator",
            )
            result.transitions = [transition.to_dict() for transition in transitions]
        return result

