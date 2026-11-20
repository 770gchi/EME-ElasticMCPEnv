#!/usr/bin/env python3
"""Create a reproducible Construction/Validation split from Build traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from hybrid_mcp_rl.benchmarks import SPLIT_ALGORITHM, split_episode_traces
from hybrid_mcp_rl.traces import load_jsonl, validate_traces, write_jsonl


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(traces, path: Path) -> dict[str, Any]:
    tools = Counter(
        event.content["tool_name"]
        for trace in traces
        for event in trace.events
        if event.kind == "action"
    )
    return {
        "path": path.name,
        "sha256": _sha256(path),
        "episodes": len(traces),
        "transitions": sum(event.kind == "observation" for trace in traces for event in trace.events),
        "episode_ids": [trace.episode_id for trace in traces],
        "tool_counts": dict(sorted(tools.items())),
    }


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-build", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=20261104)
    args = parser.parse_args()

    source = Path(args.input_build).resolve()
    traces = load_jsonl(source)
    validation = validate_traces(traces)
    if not validation.valid:
        errors = "; ".join(f"{issue.code}: {issue.message}" for issue in validation.issues if issue.severity == "error")
        raise SystemExit(f"invalid input traces: {errors}")
    construction, held_out = split_episode_traces(
        traces,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    construction_path = write_jsonl(construction, output / "construction.jsonl")
    validation_path = write_jsonl(held_out, output / "validation.jsonl")
    manifest = {
        "schema_version": 1,
        "algorithm": SPLIT_ALGORITHM,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "source": {"sha256": _sha256(source), "episodes": len(traces)},
        "construction": _summary(construction, construction_path),
        "validation": _summary(held_out, validation_path),
    }
    manifest["episode_overlap"] = len(
        set(manifest["construction"]["episode_ids"]) & set(manifest["validation"]["episode_ids"])
    )
    _atomic_json(output / "split_manifest.json", manifest)
    print(json.dumps({"output": str(output), "construction_episodes": len(construction), "validation_episodes": len(held_out)}, sort_keys=True))


if __name__ == "__main__":
    main()
