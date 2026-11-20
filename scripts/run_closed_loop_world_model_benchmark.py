#!/usr/bin/env python3
"""Run the no-API closed-loop WM -> action trace -> Reference benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.benchmarks.closed_loop import run_closed_loop_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/closed_loop_world_model_benchmark.json")
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--split", action="append", choices=("validation", "test"), dest="splits")
    args = parser.parse_args()
    report = run_closed_loop_benchmark(
        seed=args.seed,
        evaluation_splits=args.splits or ("validation", "test"),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {name: value["summary"] for name, value in report["baselines"].items()},
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
