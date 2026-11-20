#!/usr/bin/env python3
"""Freeze a full Validation run configuration for one-time Test evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from hybrid_mcp_rl.benchmarks import LLMBenchmarkProtocol


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    parser.add_argument("--validation-report", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--source-manifest", required=True, help="Pinned upstream export manifest containing official Build/Test hashes")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report_path = Path(args.validation_report)
    manifest_path = Path(args.split_manifest)
    source_manifest_path = Path(args.source_manifest)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if report.get("evaluation_role") != "validation" or report.get("limited_test_prefix") is not None:
        raise SystemExit("only a complete validation report can be frozen")
    protocol = LLMBenchmarkProtocol.from_dict(report["benchmark_protocol"])
    if report["inputs"]["construction_sha256"] != manifest["construction"]["sha256"]:
        raise SystemExit("validation construction input does not match split manifest")
    if report["inputs"]["evaluation_sha256"] != manifest["validation"]["sha256"]:
        raise SystemExit("validation evaluation input does not match split manifest")
    if manifest["source"]["sha256"] != source_manifest["splits"]["build"]["sha256"]:
        raise SystemExit("split source does not match pinned upstream Build")
    if protocol.environment_sha256 != source_manifest["environment"]["sha256"]:
        raise SystemExit("environment contract does not match pinned upstream manifest")
    provider_errors = sum(result["generation"]["provider_errors"] for result in report["results"])
    if provider_errors:
        raise SystemExit(f"cannot freeze a run with {provider_errors} provider errors")

    frozen = {
        "schema_version": 1,
        "protocol": protocol.to_dict(),
        "selected_from": {
            "validation_report_sha256": _sha256(report_path),
            "split_manifest_sha256": _sha256(manifest_path),
            "source_manifest_sha256": _sha256(source_manifest_path),
            "validation_sha256": manifest["validation"]["sha256"],
            "official_test_sha256": source_manifest["splits"]["test"]["sha256"],
        },
    }
    _atomic_json(Path(args.output), frozen)
    print(json.dumps({"output": args.output, "configuration_hash": protocol.configuration_hash}, sort_keys=True))


if __name__ == "__main__":
    main()
