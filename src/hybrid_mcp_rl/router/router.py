"""Configurable trust and risk routing across the three executors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from hybrid_mcp_rl.common.models import RouteDecision, ToolCall, ToolResult
from hybrid_mcp_rl.envs.program import ProgramExecutor
from hybrid_mcp_rl.envs.store import EpisodeStore
from hybrid_mcp_rl.worldbook.simulator import WorldbookSimulator
from .strategies import RoutingInputs, RouterStrategy, get_strategy


class HybridRouter:
    def __init__(
        self,
        store: EpisodeStore,
        program: ProgramExecutor,
        simulator: WorldbookSimulator,
        config: dict[str, Any],
        *,
        strategy: str | RouterStrategy | None = None,
        calibration_records: Callable[[], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.store, self.program, self.simulator, self.config = store, program, simulator, config
        self.version = str(config.get("version", "1"))
        self.strategy = get_strategy(strategy or config.get("strategy", "risk_calibration_aware")) if isinstance(strategy or config.get("strategy", "risk_calibration_aware"), str) else strategy
        self.calibration_records = calibration_records or (lambda: [])

    def _candidate_mismatch_rate(self, candidate: ToolResult | None) -> float:
        if candidate is None:
            return 0.0
        rule_ids = {item.removeprefix("worldbook:") for item in candidate.provenance if item.startswith("worldbook:")}
        relevant = []
        for record in self.calibration_records():
            provenance = (record.get("simulator_candidate") or {}).get("provenance", [])
            if rule_ids & {item.removeprefix("worldbook:") for item in provenance if item.startswith("worldbook:")}:
                relevant.append(record)
        return sum(bool(record.get("is_mismatch")) for record in relevant) / len(relevant) if relevant else 0.0

    def decide(self, call: ToolCall) -> tuple[RouteDecision, ToolResult | None]:
        program_supported = self.program.supports(call)
        candidate = None if program_supported else self.simulator.preview(call)
        order = self.store.get_order(call.episode_id, str(call.arguments.get("order_id", "")))
        inputs = RoutingInputs(call, program_supported, candidate, order, self.config, self._candidate_mismatch_rate(candidate))
        return self.strategy.select(inputs), candidate

