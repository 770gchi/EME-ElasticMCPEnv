#!/usr/bin/env python3
"""Run a versioned benchmark suite and emit a reproducible JSON report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.evaluation import BenchmarkRunner, load_suite


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=root / "examples/ecommerce_support/tasks/benchmark_v1.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = BenchmarkRunner().run(load_suite(args.suite))
    serialized = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False, sort_keys=True))
    if report["summary"]["case_success_rate"] < 1.0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

