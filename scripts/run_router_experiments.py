#!/usr/bin/env python3
"""Run router baselines, threshold sweeps, ablations, and Pareto analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.evaluation import load_suite, run_ablations, run_strategy_baselines, run_threshold_sweep


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=root / "examples/ecommerce_support/tasks/benchmark_v1.json")
    parser.add_argument("--output", type=Path, default=root / "work/router_experiments.json")
    args = parser.parse_args()
    suite = load_suite(args.suite)
    report = {
        "suite_id": suite.suite_id,
        "baselines": run_strategy_baselines(suite),
        "threshold_sweep": run_threshold_sweep(suite),
        "ablations": run_ablations(suite),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"suite_id": suite.suite_id, "pareto": report["baselines"]["pareto"], "strategies": report["baselines"]["strategies"], "sweep_points": len(report["threshold_sweep"])}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

