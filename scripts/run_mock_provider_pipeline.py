#!/usr/bin/env python3
"""Run the complete M6-B provider pipeline locally without credentials."""

from __future__ import annotations

import argparse
import json

from hybrid_mcp_rl.data_generation import MockTextProvider, ProviderGenerationPipeline, generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/m6b_mock")
    parser.add_argument("--limit", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    tasks, trajectories, _, _ = generate_dataset(args.seed)
    selected_tasks = tasks[: args.limit]
    selected_trajectories = trajectories[: args.limit]
    responses = [
        json.dumps({"task": task.to_dict(), "trajectory": trajectory.to_dict()}, ensure_ascii=False)
        for task, trajectory in zip(selected_tasks, selected_trajectories, strict=True)
    ]
    pipeline = ProviderGenerationPipeline(MockTextProvider(responses), model="mock-model", seed=args.seed)
    manifest = pipeline.run_and_write(selected_tasks, args.output)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
