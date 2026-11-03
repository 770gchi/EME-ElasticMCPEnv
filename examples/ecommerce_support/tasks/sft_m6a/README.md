# Verified M6-A dataset

This directory contains the frozen, API-free deterministic dataset produced by `scripts/generate_sft_data.py`.

- `tasks.jsonl` contains versioned `TaskSpec` records.
- `trajectories.jsonl` contains provider-neutral user/assistant/tool messages.
- `verification.jsonl` contains executable verifier reports and environment lineage.
- `manifest.json` freezes hashes, split counts, generator seed, verification counts, and leakage-audit results.

Every task is executed in a fresh environment seeded from its own initial state before it can enter the dataset. Train, validation, and test use disjoint entity IDs, state/rule template IDs, and expression families.
