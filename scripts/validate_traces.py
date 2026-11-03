#!/usr/bin/env python3
"""Validate canonical or legacy-compatible Hybrid MCP JSONL traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.traces import load_jsonl, validate_traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_file", type=Path)
    parser.add_argument("--strict", action="store_true", help="Treat warnings as a failure")
    args = parser.parse_args()
    traces = load_jsonl(args.trace_file)
    report = validate_traces(traces)
    summary = {
        "episodes": len(traces),
        "events": sum(len(trace.events) for trace in traces),
        "errors": report.error_count,
        "warnings": report.warning_count,
        "issues": [issue.to_dict() for issue in report.issues],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not report.valid or (args.strict and report.warning_count):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

