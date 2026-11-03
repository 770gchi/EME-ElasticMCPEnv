#!/usr/bin/env python3
"""Generate and verify a small provider-backed dataset with DeepSeek."""

from __future__ import annotations

import argparse
import json

from hybrid_mcp_rl.data_generation import (
    DeepSeekProvider,
    OpenAICompatibleSettings,
    ProviderGenerationPipeline,
    ProviderRetryPolicy,
    RateLimitedProvider,
    RetryingProvider,
    generate_dataset,
    load_local_environment,
)


def _balanced(tasks, limit):
    groups = {split: [task for task in tasks if task.lineage.split == split] for split in ("train", "validation", "test")}
    selected = []
    while len(selected) < limit and any(groups.values()):
        for split in groups:
            if groups[split] and len(selected) < limit:
                selected.append(groups[split].pop(0))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/m6b_deepseek")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    load_local_environment()
    settings = OpenAICompatibleSettings.from_environment()
    tasks, _, _, _ = generate_dataset(args.seed)
    selected = _balanced(tasks, max(1, min(args.limit, len(tasks))))
    provider = DeepSeekProvider(settings)
    provider = RetryingProvider(provider, ProviderRetryPolicy(3, 1.0))
    provider = RateLimitedProvider(provider, settings.requests_per_minute)
    pipeline = ProviderGenerationPipeline(
        provider,
        model=settings.model,
        temperature=0.0,
        max_tokens=8192,
        seed=args.seed,
        max_repairs=1,
        timeout_seconds=settings.timeout_seconds,
        require_novelty=True,
    )
    print(json.dumps(pipeline.run_and_write(selected, args.output), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
