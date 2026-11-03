"""Comparable, explainable routing strategy baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from hybrid_mcp_rl.common.models import RouteDecision, ToolCall, ToolResult


@dataclass(frozen=True, slots=True)
class RoutingInputs:
    call: ToolCall
    program_supported: bool
    simulator_candidate: ToolResult | None
    order: dict[str, Any] | None
    config: dict[str, Any]
    calibration_mismatch_rate: float

    def cost(self, executor: str) -> float:
        return float(self.config["costs"][executor])


class RouterStrategy(Protocol):
    name: str

    def select(self, inputs: RoutingInputs) -> RouteDecision: ...


class AlwaysSandboxStrategy:
    name = "always_sandbox"

    def select(self, inputs: RoutingInputs) -> RouteDecision:
        return RouteDecision(["sandbox"], "sandbox", "Baseline sends every call to sandbox", 1.0, inputs.cost("sandbox"))


class ProgramElseSandboxStrategy:
    name = "program_else_sandbox"

    def select(self, inputs: RoutingInputs) -> RouteDecision:
        if inputs.program_supported:
            return RouteDecision(["program"], "program", "Program implementation available", 1.0, inputs.cost("program"))
        return RouteDecision(["sandbox"], "sandbox", "No program implementation; baseline uses sandbox", 1.0, inputs.cost("sandbox"))


class StaticConfidenceStrategy:
    name = "static_confidence"

    def select(self, inputs: RoutingInputs) -> RouteDecision:
        if inputs.program_supported:
            return RouteDecision(["program"], "program", "Program implementation available", 1.0, inputs.cost("program"))
        candidate = inputs.simulator_candidate
        threshold = float(inputs.config["simulator_min_confidence"])
        if candidate and candidate.ok and not candidate.needs_calibration and candidate.confidence >= threshold:
            return RouteDecision(["simulator", "sandbox"], "simulator", f"Simulator confidence {candidate.confidence:.3f} >= {threshold:.3f}", candidate.confidence, inputs.cost("simulator"))
        return RouteDecision(["simulator", "sandbox"], "sandbox", "Simulator lacks threshold-qualified coverage", 1.0, inputs.cost("sandbox"))


class RiskAwareStrategy(StaticConfidenceStrategy):
    name = "risk_aware"

    def select(self, inputs: RoutingInputs) -> RouteDecision:
        base = super().select(inputs)
        if base.selected != "simulator":
            return base
        reasons: list[str] = []
        order = inputs.order
        if order:
            if order["total"] >= float(inputs.config["high_value_refund_threshold"]):
                reasons.append("high-value refund")
            if order["refund_risk"] in set(inputs.config["sandbox_risk_flags"]):
                reasons.append(f"risk flag {order['refund_risk']}")
        if reasons:
            return RouteDecision(["simulator", "sandbox"], "sandbox", "; ".join(reasons), 1.0, inputs.cost("sandbox"))
        return RouteDecision(base.candidates, base.selected, "Evidence-backed rule passed confidence and risk policy", base.confidence, base.estimated_cost)


class RiskCalibrationAwareStrategy(RiskAwareStrategy):
    name = "risk_calibration_aware"

    def select(self, inputs: RoutingInputs) -> RouteDecision:
        base = super().select(inputs)
        if base.selected != "simulator":
            return base
        threshold = float(inputs.config.get("max_calibration_mismatch_rate", 0.2))
        if inputs.calibration_mismatch_rate > threshold:
            return RouteDecision(
                ["simulator", "sandbox"],
                "sandbox",
                f"Historical rule mismatch rate {inputs.calibration_mismatch_rate:.3f} > {threshold:.3f}",
                1.0,
                inputs.cost("sandbox"),
            )
        return RouteDecision(base.candidates, base.selected, "Confidence, risk, and calibration history passed", base.confidence, base.estimated_cost)


STRATEGIES: dict[str, RouterStrategy] = {
    strategy.name: strategy
    for strategy in (
        AlwaysSandboxStrategy(),
        ProgramElseSandboxStrategy(),
        StaticConfidenceStrategy(),
        RiskAwareStrategy(),
        RiskCalibrationAwareStrategy(),
    )
}


def get_strategy(name: str) -> RouterStrategy:
    try:
        return STRATEGIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown router strategy {name!r}; choose from {sorted(STRATEGIES)}") from exc

