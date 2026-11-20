#!/usr/bin/env python3
"""Run comparable Direct, Trace-RAG, and Worldbook LLM environment models."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import hashlib
import sys
from pathlib import Path
from typing import Any

from hybrid_mcp_rl.benchmarks import (
    LLMWorldModelConfig,
    LLMBenchmarkProtocol,
    ReconstructionBenchmarkRunner,
    StructuredLLMWorldModelBaseline,
    audit_splits,
    cases_from_traces,
    input_fingerprint,
    paired_cluster_bootstrap,
)
from hybrid_mcp_rl.data_generation import (
    DeepSeekProvider,
    FileCachedProvider,
    OpenAICompatibleSettings,
    ProviderRetryPolicy,
    RateLimitedProvider,
    RetryingProvider,
    load_local_environment,
)
from hybrid_mcp_rl.traces import load_jsonl


MODES = ("direct", "trace_rag", "worldbook")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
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


class _RecordingBaseline:
    def __init__(self, baseline: StructuredLLMWorldModelBaseline) -> None:
        self.baseline = baseline
        self.name = baseline.name
        self.predictions: dict[str, Any] = {}

    def predict(self, query):
        prediction = self.baseline.predict(query)
        self.predictions[query.case_id] = prediction
        return prediction


class _FrozenPredictions:
    def __init__(self, name: str, predictions: dict[str, Any]) -> None:
        self.name = name
        self.predictions = predictions

    def predict(self, query):
        return self.predictions[query.case_id]


def _score_once(runner, baseline, test_cases, build_fingerprints):
    recording = _RecordingBaseline(baseline)
    all_result = runner.run(recording, test_cases)
    frozen = _FrozenPredictions(baseline.name, recording.predictions)
    seen = [case for case in test_cases if input_fingerprint(case.input) in build_fingerprints]
    unseen = [case for case in test_cases if input_fingerprint(case.input) not in build_fingerprints]
    all_result["by_tool"] = {
        tool: runner.run(frozen, [case for case in test_cases if case.input.tool_name == tool])["summary"]
        for tool in sorted({case.input.tool_name for case in test_cases})
    }
    return {
        "all": all_result,
        "seen_exact_input": runner.run(frozen, seen),
        "unseen_exact_input": runner.run(frozen, unseen),
        "generation": baseline.generation_summary(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True, help="Canonical build trace JSONL")
    parser.add_argument("--test", required=True, help="Canonical hidden-label test trace JSONL")
    parser.add_argument("--environment", required=True, help="Agent-visible policy/tool contract (JSON or text)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default="work/provider_cache/llm-world-model")
    parser.add_argument("--env-file", default=".env.local")
    parser.add_argument("--evaluation-role", required=True, choices=("smoke", "validation", "test"))
    parser.add_argument("--frozen-config", help="Required for test; produced by freeze_llm_benchmark_protocol.py")
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--limit", type=int, default=None, help="Deterministic test prefix; intended for smoke runs")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-prompt-chars", type=int, default=200_000)
    parser.add_argument("--retry-attempts", type=int, default=3)
    parser.add_argument("--max-repairs", type=int, choices=(0, 1), default=1)
    args = parser.parse_args()

    if args.evaluation_role == "test" and not args.frozen_config:
        parser.error("test runs require --frozen-config")
    if args.evaluation_role != "test" and args.frozen_config:
        parser.error("--frozen-config is only valid for test runs")
    if args.evaluation_role != "smoke" and args.limit is not None:
        parser.error("--limit is only valid for smoke runs")
    frozen_overrides = {"--modes", "--top-k", "--temperature", "--max-tokens", "--max-prompt-chars", "--max-repairs", "--retry-attempts"}
    if args.evaluation_role == "test" and any(argument.split("=", 1)[0] in frozen_overrides for argument in sys.argv[1:]):
        parser.error("test generation/retry settings come only from --frozen-config")

    requested_modes = tuple(item.strip() for item in args.modes.split(",") if item.strip())
    modes = requested_modes
    unknown = set(modes) - set(MODES)
    if not modes or unknown:
        parser.error(f"--modes must contain only {', '.join(MODES)}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    load_local_environment(args.env_file)
    settings = OpenAICompatibleSettings.from_environment()
    construction_hash = _sha256(args.build)
    evaluation_hash = _sha256(args.test)
    environment_hash = _sha256(args.environment)
    if args.frozen_config:
        frozen = json.loads(Path(args.frozen_config).read_text(encoding="utf-8"))
        protocol = LLMBenchmarkProtocol.from_dict(frozen["protocol"])
        if protocol.model != settings.model or protocol.provider_base_url != settings.base_url:
            parser.error("configured provider endpoint/model does not match frozen protocol")
        if protocol.construction_sha256 != construction_hash or protocol.environment_sha256 != environment_hash:
            parser.error("construction or environment input does not match frozen protocol")
        if evaluation_hash != frozen.get("selected_from", {}).get("official_test_sha256"):
            parser.error("evaluation input is not the official Test frozen by the source manifest")
        modes = protocol.modes
        temperature = protocol.temperature
        max_tokens = protocol.max_tokens
        top_k = protocol.top_k
        max_prompt_chars = protocol.max_prompt_chars
        max_repairs = protocol.max_repairs
        timeout_seconds = protocol.timeout_seconds
        retry_attempts = protocol.retry_attempts
    else:
        temperature = args.temperature
        max_tokens = args.max_tokens
        top_k = args.top_k
        max_prompt_chars = args.max_prompt_chars
        max_repairs = args.max_repairs
        timeout_seconds = settings.timeout_seconds
        retry_attempts = args.retry_attempts
        protocol = LLMBenchmarkProtocol(
            provider_base_url=settings.base_url,
            model=settings.model,
            modes=modes,
            temperature=temperature,
            max_tokens=max_tokens,
            top_k=top_k,
            max_prompt_chars=max_prompt_chars,
            max_repairs=max_repairs,
            timeout_seconds=timeout_seconds,
            retry_attempts=retry_attempts,
            construction_sha256=construction_hash,
            environment_sha256=environment_hash,
        )
    build_cases = cases_from_traces(load_jsonl(args.build))
    test_cases = cases_from_traces(load_jsonl(args.test))
    if args.limit is not None:
        test_cases = test_cases[: args.limit]
    environment_description = Path(args.environment).read_text(encoding="utf-8")

    transport = DeepSeekProvider(settings)
    rate_limited = RateLimitedProvider(transport, settings.requests_per_minute)
    retried = RetryingProvider(rate_limited, ProviderRetryPolicy(retry_attempts, 1.0))
    provider = FileCachedProvider(retried, args.cache_dir)
    runner = ReconstructionBenchmarkRunner()
    build_fingerprints = {input_fingerprint(case.input) for case in build_cases}
    results = []
    for mode in modes:
        baseline = StructuredLLMWorldModelBaseline(
            provider,
            build_cases,
            LLMWorldModelConfig(
                mode=mode,
                environment_description=environment_description,
                model=settings.model,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
                top_k=top_k,
                max_prompt_chars=max_prompt_chars,
                max_repairs=max_repairs,
            ),
        )
        results.append(_score_once(runner, baseline, test_cases, build_fingerprints))

    report = {
        "schema_version": 1,
        "protocol": "same-provider-hidden-label-reconstruction-v1",
        "evaluation_role": args.evaluation_role,
        "build_cases": len(build_cases),
        "test_cases": len(test_cases),
        "evaluation_cases": len(test_cases),
        "limited_test_prefix": args.limit,
        "split_audit": audit_splits(build_cases, test_cases),
        "provider": settings.to_dict(),
        "inputs": {
            "construction_sha256": construction_hash,
            "evaluation_sha256": evaluation_hash,
            "environment_sha256": environment_hash,
        },
        "benchmark_protocol": protocol.to_dict(),
        "results": results,
    }
    report["paired_comparisons"] = [
        paired_cluster_bootstrap(left["all"], right["all"])
        for index, left in enumerate(results)
        for right in results[index + 1 :]
    ]
    output = Path(args.output)
    _atomic_json(output, report)
    print(json.dumps({"output": str(output), "modes": modes, "build_cases": len(build_cases), "test_cases": len(test_cases)}, sort_keys=True))


if __name__ == "__main__":
    main()
