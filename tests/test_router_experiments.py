from pathlib import Path

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.evaluation import load_suite, run_ablations, run_strategy_baselines, run_threshold_sweep
from hybrid_mcp_rl.router.strategies import STRATEGIES, get_strategy

ROOT = Path(__file__).resolve().parents[1]
SUITE = load_suite(ROOT / "examples/ecommerce_support/tasks/benchmark_v1.json")


def test_all_named_router_strategies_are_available():
    assert set(STRATEGIES) == {"always_sandbox", "program_else_sandbox", "static_confidence", "risk_aware", "risk_calibration_aware"}
    assert get_strategy("risk_aware").name == "risk_aware"


def test_router_baselines_expose_fidelity_safety_cost_tradeoff():
    report = run_strategy_baselines(SUITE)
    strategies = report["strategies"]

    assert strategies["always_sandbox"]["unnecessary_sandbox_rate"] == 1.0
    assert strategies["program_else_sandbox"]["estimated_cost"] > strategies["risk_aware"]["estimated_cost"]
    assert strategies["static_confidence"]["estimated_cost"] < strategies["risk_aware"]["estimated_cost"]
    assert strategies["static_confidence"]["unsafe_miss_rate"] > 0
    assert strategies["risk_aware"]["final_state_accuracy"] == 1.0
    assert strategies["risk_calibration_aware"]["route_accuracy"] == 1.0
    assert report["pareto"] == ["risk_aware", "risk_calibration_aware", "static_confidence"]


def test_threshold_sweep_and_ablations_have_expected_shape():
    sweep = run_threshold_sweep(SUITE, confidence_thresholds=(0.8, 0.95), high_value_thresholds=(100.0, 200.0))
    ablations = run_ablations(SUITE)

    assert len(sweep) == 4
    assert all("estimated_cost" in point and "final_state_accuracy" in point for point in sweep)
    assert set(ablations) == {"full", "without_calibration_history", "without_risk_features", "without_simulator"}
    assert ablations["without_risk_features"]["unsafe_miss_rate"] > ablations["full"]["unsafe_miss_rate"]


def test_calibration_aware_strategy_falls_back_after_observed_rule_mismatch():
    calibrated = HybridEnvironment(router_strategy="risk_calibration_aware")
    calibrated.call("create_refund", {"order_id": "ord-300", "reason": "late"}, "calibration-source", "source")
    calibrated.reset("after-calibration")
    after = calibrated.call("create_refund", {"order_id": "ord-100", "reason": "normal"}, "after-calibration", "after")

    risk_only = HybridEnvironment(router_strategy="risk_aware")
    risk_only.call("create_refund", {"order_id": "ord-300", "reason": "late"}, "risk-source", "risk-source")
    risk_only.reset("risk-after")
    without_history = risk_only.call("create_refund", {"order_id": "ord-100", "reason": "normal"}, "risk-after", "risk-after")

    assert after.executor_type == "sandbox"
    assert "Historical rule mismatch rate" in calibrated.route_log[-1]["decision"]["reason"]
    assert without_history.executor_type == "simulator"

