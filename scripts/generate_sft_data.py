#!/usr/bin/env python3
"""Generate the deterministic, verified M6-A JSONL dataset without an API."""

from __future__ import annotations

import argparse
import json

from hybrid_mcp_rl.data_generation import write_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="examples/ecommerce_support/tasks/sft_m6a")
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.output, args.seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
