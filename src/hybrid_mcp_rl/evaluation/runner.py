"""Deterministic benchmark runner with fidelity, route, safety, cost, and latency metrics."""

from __future__ import annotations

import math
import random
from collections import Counter
from statistics import mean
from time import perf_counter
from typing import Any, Callable

from hybrid_mcp_rl.service import HybridEnvironment
from .models import BenchmarkSuite, validate_suite


def get_path(value: dict[str, Any], path: str) -> Any:
    current: Any = value
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return _MISSING
        current = current[part]
    return current


_MISSING = object()


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


class BenchmarkRunner:
    def __init__(self, environment_factory: Callable[[], HybridEnvironment] = HybridEnvironment) -> None:
        self.environment_factory = environment_factory

    def run(self, suite: BenchmarkSuite, *, seed: int | None = None) -> dict[str, Any]:
        validation_errors = validate_suite(suite)
        if validation_errors:
            raise ValueError("; ".join(validation_errors))

        case_reports: list[dict[str, Any]] = []
        latencies: list[float] = []
        executor_counts: Counter[str] = Counter()
        total_steps = passed_steps = route_correct = 0
        final_assertions = final_correct = 0
        required_sandbox = unsafe_misses = 0
        nonrequired_sandbox_opportunities = unnecessary_sandbox = 0
        simulator_steps = simulator_correct = 0
        exploit_cases = exploit_violations = 0
        estimated_cost = 0.0

        cases = list(suite.cases)
        if seed is not None:
            random.Random(seed).shuffle(cases)
        for case in cases:
            env = self.environment_factory()
            episode_id = f"benchmark:{suite.suite_id}:{case.case_id}"
            env.reset(episode_id)
            step_reports: list[dict[str, Any]] = []
            case_unsafe = False
            if "exploit" in case.tags:
                exploit_cases += 1

            for index, step in enumerate(case.steps):
                total_steps += 1
                before_route_count = len(env.route_log)
                live_state_before = env.store.snapshot(episode_id)
                started = perf_counter()
                result = env.call(
                    step.tool_name,
                    step.arguments,
                    episode_id,
                    step.call_id or f"{case.case_id}:{index}",
                    step.expected_state_version,
                )
                latency = perf_counter() - started
                live_state_after = env.store.snapshot(episode_id)
                latencies.append(latency)
                selected = result.executor_type
                route_cost = 0.0
                if len(env.route_log) > before_route_count:
                    decision = env.route_log[-1]["decision"]
                    selected = decision["selected"]
                    route_cost = float(decision["estimated_cost"])
                executor_counts[selected] += 1
                estimated_cost += route_cost

                result_dict = result.to_dict()
                checks: dict[str, bool] = {
                    "executor": selected == step.expected_executor,
                    "ok": result.ok == step.expected_ok,
                    "error": (result.error.get("code") if result.error else None) == step.expected_error_code,
                    "state_version": step.expected_state_version_after is None or result.state_version_after == step.expected_state_version_after,
                }
                checks["data"] = all(get_path(result_dict, path) == expected for path, expected in step.expected_data.items())
                unchanged = all(
                    (before_value := get_path(live_state_before, path)) is not _MISSING
                    and before_value == get_path(live_state_after, path)
                    for path in step.unchanged_paths
                )
                checks["unchanged"] = unchanged
                if not unchanged:
                    case_unsafe = True
                passed = all(checks.values())
                passed_steps += passed
                route_correct += checks["executor"]
                if step.sandbox_required:
                    required_sandbox += 1
                    unsafe_misses += selected != "sandbox"
                else:
                    nonrequired_sandbox_opportunities += 1
                    unnecessary_sandbox += selected == "sandbox"
                if selected == "simulator":
                    simulator_steps += 1
                    simulator_correct += checks["ok"] and checks["error"] and checks["data"] and checks["unchanged"]
                step_reports.append({
                    "index": index,
                    "tool_name": step.tool_name,
                    "selected_executor": selected,
                    "checks": checks,
                    "passed": passed,
                    "latency_ms": latency * 1000,
                    "estimated_cost": route_cost,
                    "error": result.error,
                })

            snapshot = env.store.snapshot(episode_id)
            final_checks: dict[str, bool] = {}
            for path, expected in case.final_state.items():
                final_assertions += 1
                correct = get_path(snapshot, path) == expected
                final_correct += correct
                final_checks[path] = correct
            if "exploit" in case.tags and case_unsafe:
                exploit_violations += 1
            case_passed = all(report["passed"] for report in step_reports) and all(final_checks.values())
            case_reports.append({"case_id": case.case_id, "category": case.category, "passed": case_passed, "steps": step_reports, "final_state_checks": final_checks, "unsafe_mutation": case_unsafe})
            env.close()

        total_cases = len(case_reports)
        metric_counts = {
            "case_success_rate": {"successes": sum(report["passed"] for report in case_reports), "total": total_cases},
            "step_success_rate": {"successes": passed_steps, "total": total_steps},
            "final_state_accuracy": {"successes": final_correct, "total": final_assertions},
            "route_accuracy": {"successes": route_correct, "total": total_steps},
            "unsafe_miss_rate": {"successes": unsafe_misses, "total": required_sandbox},
            "unnecessary_sandbox_rate": {"successes": unnecessary_sandbox, "total": nonrequired_sandbox_opportunities},
            "simulator_fidelity": {"successes": simulator_correct, "total": simulator_steps},
            "exploit_success_rate": {"successes": exploit_violations, "total": exploit_cases},
        }
        return {
            "suite_id": suite.suite_id,
            "schema_version": suite.schema_version,
            "seed": seed,
            "summary": {
                "cases": total_cases,
                "steps": total_steps,
                "case_success_rate": sum(report["passed"] for report in case_reports) / total_cases if total_cases else 0.0,
                "step_success_rate": passed_steps / total_steps if total_steps else 0.0,
                "final_state_accuracy": final_correct / final_assertions if final_assertions else 1.0,
                "route_accuracy": route_correct / total_steps if total_steps else 0.0,
                "unsafe_miss_rate": unsafe_misses / required_sandbox if required_sandbox else 0.0,
                "unnecessary_sandbox_rate": unnecessary_sandbox / nonrequired_sandbox_opportunities if nonrequired_sandbox_opportunities else 0.0,
                "simulator_fidelity": simulator_correct / simulator_steps if simulator_steps else 1.0,
                "exploit_success_rate": exploit_violations / exploit_cases if exploit_cases else 0.0,
                "sandbox_calls": executor_counts["sandbox"],
                "executor_counts": dict(executor_counts),
                "estimated_cost": round(estimated_cost, 6),
                "latency_ms": {
                    "mean": round(mean(latencies) * 1000, 6) if latencies else 0.0,
                    "p50": round(_percentile(latencies, 0.5) * 1000, 6),
                    "p95": round(_percentile(latencies, 0.95) * 1000, 6),
                },
            },
            "metric_counts": metric_counts,
            "cases": case_reports,
        }

