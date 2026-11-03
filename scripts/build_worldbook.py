#!/usr/bin/env python3
"""Build a deterministic candidate worldbook and validate active evidence links."""

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.traces import load_jsonl, validate_traces
from hybrid_mcp_rl.worldbook.builder import BuildConfig, build_worldbook, hash_file


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, default=root / "examples/ecommerce_support/traces/refund_traces.jsonl")
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--active-worldbook", type=Path, default=root / "examples/ecommerce_support/worldbook/refund_rules.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-evidence", type=int, default=2)
    args = parser.parse_args()

    train = load_jsonl(args.traces)
    held_out = load_jsonl(args.held_out) if args.held_out else []
    validation = validate_traces([*train, *held_out])
    if not validation.valid:
        raise SystemExit(f"Trace validation failed with {validation.error_count} errors")

    source_hashes = {args.traces.name: hash_file(str(args.traces))}
    if args.held_out:
        source_hashes[args.held_out.name] = hash_file(str(args.held_out))
    result = build_worldbook(train, held_out, config=BuildConfig(min_evidence=args.min_evidence), source_hashes=source_hashes)

    active = json.loads(args.active_worldbook.read_text(encoding="utf-8"))
    trace_ids = set().union(*(trace.evidence_ids() for trace in train))
    missing = sorted({evidence for rule in active["rules"] for evidence in rule["evidence_ids"]} - trace_ids)
    if missing:
        raise SystemExit(f"Missing active-rule evidence: {missing}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result.package, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps({"active_rules_validated": len(active["rules"]), "evidence_ids": len(trace_ids), "candidate": result.report, "content_hash": result.package["manifest"]["content_hash"], "output": str(args.output) if args.output else None}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

