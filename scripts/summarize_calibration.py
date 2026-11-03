#!/usr/bin/env python3
"""Summarize versioned calibration JSONL by classification, tool, and lineage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.calibration.aggregate import aggregate_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration_file", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.calibration_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(json.dumps(aggregate_records(records), indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()

