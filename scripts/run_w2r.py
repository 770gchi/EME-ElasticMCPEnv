#!/usr/bin/env python3
"""Replay world-model action sequences in the local independent reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from hybrid_mcp_rl.evaluation import W2RChecker, W2REpisode


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--episodes", required=True, help="Schema-v1 W2R episode JSON")
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference", choices=("local_ecommerce",), default="local_ecommerce")
    args = parser.parse_args()

    source = Path(args.episodes)
    payload = source.read_bytes()
    value = json.loads(payload)
    if value.get("schema_version") != 1 or not isinstance(value.get("episodes"), list):
        raise SystemExit("unsupported W2R input schema")
    episodes = [W2REpisode.from_dict(item) for item in value["episodes"]]
    report = W2RChecker().run(episodes)
    report["reference"] = args.reference
    report["input_sha256"] = hashlib.sha256(payload).hexdigest()
    output = Path(args.output)
    _atomic_json(output, report)
    print(json.dumps({"output": str(output), "episodes": len(episodes), "reference": args.reference}, sort_keys=True))


if __name__ == "__main__":
    main()
