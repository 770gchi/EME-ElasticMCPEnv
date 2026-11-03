"""Router baseline comparison, threshold sweeps, ablations, and Pareto analysis."""

from __future__ import annotations

from itertools import product
from typing import Any

from hybrid_mcp_rl.service import HybridEnvironment
from .models import BenchmarkSuite
from .runner import BenchmarkRunner

DEFAULT_STRATEGIES = (
    "always_sandbox",
    "program_else_sandbox",
    "static_confidence",
    "risk_aware",
    "risk_calibration_aware",
)


def run_strategy_baselines(suite: BenchmarkSuite, strategies: tuple[str, ...] = DEFAULT_STRATEGIES) -> dict[str, Any]:
    reports: dict[str, Any] = {}
    for strategy in strategies:
        runner = BenchmarkRunner(lambda strategy=strategy: HybridEnvironment(router_strategy=strategy))
        reports[strategy] = runner.run(suite)
    return {"strategies": {name: report["summary"] for name, report in reports.items()}, "pareto": pareto_frontier({name: report["summary"] for name, report in reports.items()})}


def run_threshold_sweep(
    suite: BenchmarkSuite,
    confidence_thresholds: tuple[float, ...] = (0.5, 0.8, 0.95),
    high_value_thresholds: tuple[float, ...] = (100.0, 200.0, 300.0),
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for confidence, high_value in product(confidence_thresholds, high_value_thresholds):
        overrides = {"simulator_min_confidence": confidence, "high_value_refund_threshold": high_value}
        runner = BenchmarkRunner(lambda overrides=overrides: HybridEnvironment(router_strategy="risk_aware", router_overrides=overrides))
        summary = runner.run(suite)["summary"]
        points.append({"simulator_min_confidence": confidence, "high_value_refund_threshold": high_value, **summary})
    return points


def run_ablations(suite: BenchmarkSuite) -> dict[str, Any]:
    definitions = {
        "full": "risk_calibration_aware",
        "without_calibration_history": "risk_aware",
        "without_risk_features": "static_confidence",
        "without_simulator": "program_else_sandbox",
    }
    return {
        name: BenchmarkRunner(lambda strategy=strategy: HybridEnvironment(router_strategy=strategy)).run(suite)["summary"]
        for name, strategy in definitions.items()
    }


def _dominates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    left_safety = 1.0 - left["unsafe_miss_rate"]
    right_safety = 1.0 - right["unsafe_miss_rate"]
    no_worse = (
        left["estimated_cost"] <= right["estimated_cost"]
        and left["final_state_accuracy"] >= right["final_state_accuracy"]
        and left_safety >= right_safety
    )
    strictly_better = (
        left["estimated_cost"] < right["estimated_cost"]
        or left["final_state_accuracy"] > right["final_state_accuracy"]
        or left_safety > right_safety
    )
    return no_worse and strictly_better


def pareto_frontier(points: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(name for name, point in points.items() if not any(_dominates(other, point) for other_name, other in points.items() if other_name != name))

