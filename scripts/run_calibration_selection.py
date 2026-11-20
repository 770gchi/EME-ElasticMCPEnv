#!/usr/bin/env python3
"""Compare Reference-query selection policies on a hidden calibration pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.benchmarks import CalibrationSelectionBenchmark, DeterministicWorldbookBaseline, cases_from_traces, split_calibration_pool
from hybrid_mcp_rl.calibration.selection import DiversitySelection, LowestConfidenceSelection, LowestSupportSelection, RandomSelection, RiskFirstSelection, UncertaintyDiversitySelection
from hybrid_mcp_rl.traces import load_jsonl


TAU2_RETAIL_MUTATING_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pool-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--budgets", default="0,10,25,50")
    args = parser.parse_args()

    build_cases = cases_from_traces(load_jsonl(args.build))
    test_cases = cases_from_traces(load_jsonl(args.test))
    base_cases, pool_cases = split_calibration_pool(build_cases, pool_fraction=args.pool_fraction, seed=args.seed)
    budgets = tuple(int(value) for value in args.budgets.split(",") if value.strip())
    strategies = [
        RandomSelection(args.seed),
        LowestConfidenceSelection(),
        LowestSupportSelection(),
        RiskFirstSelection(),
        DiversitySelection(),
        UncertaintyDiversitySelection(),
    ]
    benchmark = CalibrationSelectionBenchmark(DeterministicWorldbookBaseline)
    report = benchmark.run(
        base_cases,
        pool_cases,
        test_cases,
        strategies=strategies,
        budgets=budgets,
        mutating_tools=TAU2_RETAIL_MUTATING_TOOLS,
    )
    report.update({"schema_version": 1, "seed": args.seed, "pool_fraction": args.pool_fraction})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "base_cases": len(base_cases), "pool_cases": len(pool_cases), "test_cases": len(test_cases)}, sort_keys=True))


if __name__ == "__main__":
    main()
