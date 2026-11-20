#!/usr/bin/env python3
"""Run no-API reconstruction baselines on canonical build and test traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.benchmarks import DeterministicWorldbookBaseline, ExactReplayBaseline, ReconstructionBenchmarkRunner, RetrievalBaseline, audit_splits, cases_from_traces, input_fingerprint, paired_cluster_bootstrap
from hybrid_mcp_rl.traces import load_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="Canonical build trace JSONL")
    parser.add_argument("--test", required=True, help="Canonical hidden-label test trace JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--retrieval-min-score", type=float, default=0.35)
    args = parser.parse_args()

    build_cases = cases_from_traces(load_jsonl(args.build))
    test_cases = cases_from_traces(load_jsonl(args.test))
    baselines = [
        ExactReplayBaseline(build_cases),
        RetrievalBaseline(build_cases, min_score=args.retrieval_min_score),
        DeterministicWorldbookBaseline(build_cases),
    ]
    runner = ReconstructionBenchmarkRunner()
    build_fingerprints = {input_fingerprint(case.input) for case in build_cases}
    seen_test_cases = [case for case in test_cases if input_fingerprint(case.input) in build_fingerprints]
    unseen_test_cases = [case for case in test_cases if input_fingerprint(case.input) not in build_fingerprints]
    def run_slice(baseline, cases):
        result = runner.run(baseline, cases)
        result["by_tool"] = {
            tool: runner.run(baseline, [case for case in cases if case.input.tool_name == tool])["summary"]
            for tool in sorted({case.input.tool_name for case in cases})
        }
        return result

    results = [
        {
            "all": run_slice(baseline, test_cases),
            "seen_exact_input": run_slice(baseline, seen_test_cases),
            "unseen_exact_input": run_slice(baseline, unseen_test_cases),
        }
        for baseline in baselines
    ]
    report = {
        "schema_version": 1,
        "build_cases": len(build_cases),
        "test_cases": len(test_cases),
        "split_audit": audit_splits(build_cases, test_cases),
        "results": results,
        "paired_comparisons": [
            paired_cluster_bootstrap(left["all"], right["all"])
            for index, left in enumerate(results)
            for right in results[index + 1 :]
        ],
        "artifacts": {
            baseline.name: baseline.report()
            for baseline in baselines
            if hasattr(baseline, "report")
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "build_cases": len(build_cases), "test_cases": len(test_cases)}, sort_keys=True))


if __name__ == "__main__":
    main()
