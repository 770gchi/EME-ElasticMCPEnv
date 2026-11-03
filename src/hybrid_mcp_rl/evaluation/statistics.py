"""Confidence intervals and multi-seed aggregation for benchmark reports."""

from __future__ import annotations

import math
from statistics import mean, stdev
from typing import Any, Callable

from .models import BenchmarkSuite
from .runner import BenchmarkRunner

PROPORTION_METRICS = (
    "case_success_rate",
    "step_success_rate",
    "final_state_accuracy",
    "route_accuracy",
    "unsafe_miss_rate",
    "unnecessary_sandbox_rate",
    "simulator_fidelity",
    "exploit_success_rate",
)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict[str, float]:
    if total == 0:
        return {"lower": 0.0, "upper": 0.0}
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return {"lower": max(0.0, center - margin), "upper": min(1.0, center + margin)}


def add_confidence_intervals(report: dict[str, Any]) -> dict[str, Any]:
    intervals = {
        metric: wilson_interval(int(counts["successes"]), int(counts["total"]))
        for metric, counts in report["metric_counts"].items()
    }
    return {**report, "confidence_intervals_95": intervals}


def run_multi_seed(
    suite: BenchmarkSuite,
    environment_factory: Callable = None,
    seeds: tuple[int, ...] = (11, 29, 47, 71, 101),
) -> dict[str, Any]:
    runner = BenchmarkRunner(environment_factory) if environment_factory else BenchmarkRunner()
    reports = [add_confidence_intervals(runner.run(suite, seed=seed)) for seed in seeds]
    aggregate: dict[str, Any] = {}
    for metric in PROPORTION_METRICS:
        values = [report["summary"][metric] for report in reports]
        standard_error = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
        aggregate[metric] = {
            "mean": mean(values),
            "seed_ci_95": {"lower": max(0.0, mean(values) - 1.96 * standard_error), "upper": min(1.0, mean(values) + 1.96 * standard_error)},
        }
    latency_means = [report["summary"]["latency_ms"]["mean"] for report in reports]
    aggregate["latency_mean_ms"] = {"mean": mean(latency_means), "min": min(latency_means), "max": max(latency_means)}
    return {"suite_id": suite.suite_id, "seeds": list(seeds), "aggregate": aggregate, "runs": reports}

