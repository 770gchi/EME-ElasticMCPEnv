#!/usr/bin/env python3
"""Run frozen benchmark splits and multi-seed confidence-interval evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.evaluation import BenchmarkRunner, load_suite, run_multi_seed


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=root / "examples/ecommerce_support/tasks/benchmark")
    parser.add_argument("--output", type=Path, default=root / "work/benchmark_corpus_report.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47, 71, 101])
    args = parser.parse_args()
    suites = {split: load_suite(args.corpus_dir / f"{split}.json") for split in ("train", "validation", "test")}
    split_reports = {split: BenchmarkRunner().run(suite, seed=args.seeds[0])["summary"] for split, suite in suites.items()}
    multi = run_multi_seed(suites["test"], seeds=tuple(args.seeds))
    compact_runs = [
        {"seed": report["seed"], "summary": report["summary"], "confidence_intervals_95": report["confidence_intervals_95"]}
        for report in multi["runs"]
    ]
    report = {"manifest": json.loads((args.corpus_dir / "manifest.json").read_text()), "splits": split_reports, "multi_seed_test": {"seeds": multi["seeds"], "aggregate": multi["aggregate"], "runs": compact_runs}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"splits": split_reports, "test_aggregate": multi["aggregate"]}, indent=2, sort_keys=True))
    if any(summary["case_success_rate"] < 1.0 for summary in split_reports.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

