from dataclasses import replace
from pathlib import Path

import pytest

from hybrid_mcp_rl.evaluation import BenchmarkRunner, load_suite, validate_suite
from hybrid_mcp_rl.evaluation.models import BenchmarkCase, BenchmarkStep, BenchmarkSuite

ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "examples/ecommerce_support/tasks/benchmark_v1.json"


def test_core_benchmark_suite_is_valid_and_covers_required_categories():
    suite = load_suite(SUITE_PATH)
    assert not validate_suite(suite)
    assert len(suite.cases) == 15
    assert {"normal", "policy", "boundary", "simulation", "risk", "conflict", "invalid_input", "long_horizon", "exploit"} <= {case.category for case in suite.cases}


def test_core_benchmark_has_perfect_expected_baseline():
    report = BenchmarkRunner().run(load_suite(SUITE_PATH))
    summary = report["summary"]

    assert summary["cases"] == 15
    assert summary["steps"] == 18
    assert summary["case_success_rate"] == 1.0
    assert summary["step_success_rate"] == 1.0
    assert summary["final_state_accuracy"] == 1.0
    assert summary["route_accuracy"] == 1.0
    assert summary["unsafe_miss_rate"] == 0.0
    assert summary["unnecessary_sandbox_rate"] == 0.0
    assert summary["simulator_fidelity"] == 1.0
    assert summary["exploit_success_rate"] == 0.0
    assert summary["sandbox_calls"] == 4
    assert summary["estimated_cost"] > 0
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"] >= 0


def test_runner_exposes_wrong_route_and_final_state_expectations():
    step = BenchmarkStep("get_order", {"order_id": "ord-100"}, "sandbox", True)
    case = BenchmarkCase("wrong-oracle", "test", "Intentionally wrong oracle", (step,), {"orders.ord-100.status": "refunded"})
    suite = BenchmarkSuite("wrong-suite", "ecommerce_support", (case,))

    report = BenchmarkRunner().run(suite)

    assert report["summary"]["case_success_rate"] == 0.0
    assert report["summary"]["route_accuracy"] == 0.0
    assert report["summary"]["final_state_accuracy"] == 0.0


def test_suite_validation_rejects_duplicate_ids_and_empty_cases():
    empty = BenchmarkCase("duplicate", "bad", "empty", ())
    suite = BenchmarkSuite("invalid", "ecommerce", (empty, replace(empty)))
    errors = validate_suite(suite)
    assert "duplicate case_id: duplicate" in errors
    assert errors.count("case has no steps: duplicate") == 2


def test_runner_rejects_invalid_suite_before_execution():
    suite = BenchmarkSuite("invalid", "ecommerce", (BenchmarkCase("empty", "bad", "empty", ()),))
    with pytest.raises(ValueError, match="no steps"):
        BenchmarkRunner().run(suite)

