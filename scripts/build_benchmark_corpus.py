#!/usr/bin/env python3
"""Generate the frozen 240-case ecommerce benchmark corpus and manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.evaluation.corpus import write_corpus


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=root / "examples/ecommerce_support/tasks/benchmark")
    parser.add_argument("--seed", type=int, default=20261029)
    args = parser.parse_args()
    print(json.dumps(write_corpus(args.output_dir, args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

