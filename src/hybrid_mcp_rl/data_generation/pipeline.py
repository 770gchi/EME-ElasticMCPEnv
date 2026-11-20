"""Audited provider pipeline: generate, repair, verify, reject, and export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .exporters import get_exporter
from .generator import audit_split_leakage, build_oracle_trajectory
from .models import TaskSpec, Trajectory
from .parsing import CandidateBundle, CandidateParseError, parse_candidate
from .prompting import PROMPT_VERSION, build_candidate_prompt, build_repair_prompt
from .provider import GenerationRequest, ProviderError, TextProvider
from .verifier import VerificationReport, validate_task, verify_trajectory


@dataclass(frozen=True, slots=True)
class RejectedCandidate:
    source_task_id: str
    category: str
    code: str
    message: str
    prompt_hash: str
    response_sha256: str | None = None
    candidate_task_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ProviderPipelineResult:
    accepted_tasks: tuple[TaskSpec, ...]
    accepted_trajectories: tuple[Trajectory, ...]
    verification_reports: tuple[VerificationReport, ...]
    rejected: tuple[RejectedCandidate, ...]
    generation_records: tuple[dict[str, Any], ...]
    manifest: dict[str, Any]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _jsonl(values: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n" for value in values)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


class ProviderGenerationPipeline:
    def __init__(self, provider: TextProvider, *, model: str | None = None, temperature: float = 0.2, max_tokens: int = 4096, seed: int = 0, max_repairs: int = 1, timeout_seconds: float = 60.0, require_novelty: bool = False) -> None:
        if max_repairs < 0:
            raise ValueError("max_repairs cannot be negative")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.max_repairs = max_repairs
        self.timeout_seconds = timeout_seconds
        self.require_novelty = require_novelty

    def _request_candidate(self, source: TaskSpec) -> tuple[CandidateBundle | None, list[dict[str, Any]], RejectedCandidate | None]:
        original_prompt = build_candidate_prompt(source)
        prompt = original_prompt
        records: list[dict[str, Any]] = []
        last_hash: str | None = None
        last_error: CandidateParseError | None = None
        for repair_index in range(self.max_repairs + 1):
            request = GenerationRequest(prompt, self.model, self.temperature, self.max_tokens, self.seed + repair_index, timeout_seconds=self.timeout_seconds)
            try:
                response = self.provider.generate(request)
            except ProviderError as exc:
                return None, records, RejectedCandidate(source.task_id, "provider", exc.category, str(exc), request.prompt_hash)
            response_hash = _sha256(response.text)
            records.append(
                {
                    "source_task_id": source.task_id,
                    "prompt_version": PROMPT_VERSION,
                    "prompt_hash": request.prompt_hash,
                    "temperature": request.temperature,
                    "seed": request.seed,
                    "repair_index": repair_index,
                    "provider": response.to_dict(),
                }
            )
            try:
                return parse_candidate(response.text), records, None
            except CandidateParseError as exc:
                last_hash, last_error = response_hash, exc
                if repair_index < self.max_repairs:
                    prompt = build_repair_prompt(original_prompt, response_hash, str(exc))
        assert last_error is not None
        return None, records, RejectedCandidate(source.task_id, "parse", last_error.category, str(last_error), _sha256(original_prompt), last_hash)

    def run(self, source_tasks: list[TaskSpec]) -> ProviderPipelineResult:
        accepted_tasks: list[TaskSpec] = []
        accepted_trajectories: list[Trajectory] = []
        reports: list[VerificationReport] = []
        rejected: list[RejectedCandidate] = []
        generation_records: list[dict[str, Any]] = []
        seen_task_ids: set[str] = set()
        seen_requests: set[str] = set()
        capabilities = self.provider.capabilities()

        for source in source_tasks:
            bundle, records, failure = self._request_candidate(source)
            generation_records.extend(records)
            original_prompt_hash = records[0]["prompt_hash"] if records else _sha256(build_candidate_prompt(source))
            prompt_hash = records[-1]["prompt_hash"] if records else original_prompt_hash
            if failure:
                rejected.append(failure)
                continue
            assert bundle is not None
            task = bundle.task
            final_record = records[-1]
            response_meta = final_record["provider"]
            task = replace(
                task,
                lineage=replace(
                    task.lineage,
                    generator="provider_candidate",
                    generator_version=PROMPT_VERSION,
                    provider=capabilities.name,
                    provider_version=capabilities.version,
                ),
            )
            trajectory = bundle.trajectory or build_oracle_trajectory(task, bundle.tool_calls)
            trajectory = replace(
                trajectory,
                generator={
                    "provider": capabilities.name,
                    "provider_version": capabilities.version,
                    "model": response_meta["model"],
                    "prompt_version": PROMPT_VERSION,
                    "prompt_hash": prompt_hash,
                    "original_prompt_hash": original_prompt_hash,
                    "temperature": final_record["temperature"],
                    "seed": final_record["seed"],
                    "repair_index": final_record["repair_index"],
                    "usage": response_meta["usage"],
                    "latency_ms": response_meta["latency_ms"],
                    "attempts": response_meta["attempts"],
                },
            )

            if task.lineage.split != source.lineage.split:
                rejected.append(RejectedCandidate(source.task_id, "lineage", "split_changed", "provider changed the source split", prompt_hash, candidate_task_id=task.task_id))
                continue
            normalized_request = " ".join(task.user_request.casefold().split())
            normalized_source_request = " ".join(source.user_request.casefold().split())
            if self.require_novelty and (task.task_id == source.task_id or normalized_request == normalized_source_request):
                rejected.append(RejectedCandidate(source.task_id, "novelty", "source_copy", "provider copied the source task_id or user_request", prompt_hash, candidate_task_id=task.task_id))
                continue
            if self.require_novelty and not task.task_id.startswith(source.task_id + "-deepseek-"):
                rejected.append(RejectedCandidate(source.task_id, "novelty", "invalid_task_namespace", "candidate task_id is outside the reserved source-specific namespace", prompt_hash, candidate_task_id=task.task_id))
                continue
            task_issues = validate_task(task)
            if task_issues:
                issue = task_issues[0]
                rejected.append(RejectedCandidate(source.task_id, "task_schema", issue.code, issue.message, prompt_hash, candidate_task_id=task.task_id))
                continue
            request_fingerprint = _sha256(normalized_request)
            if task.task_id in seen_task_ids or request_fingerprint in seen_requests:
                rejected.append(RejectedCandidate(source.task_id, "deduplication", "duplicate_candidate", "task ID or normalized request is duplicated", prompt_hash, candidate_task_id=task.task_id))
                continue
            try:
                report = verify_trajectory(task, trajectory)
            except Exception as exc:
                rejected.append(RejectedCandidate(source.task_id, "verifier", "runtime_error", f"{type(exc).__name__}: {exc}", prompt_hash, candidate_task_id=task.task_id))
                continue
            if not report.passed:
                issue = report.issues[0]
                rejected.append(RejectedCandidate(source.task_id, "verifier", issue.code, issue.message, prompt_hash, candidate_task_id=task.task_id))
                continue
            seen_task_ids.add(task.task_id)
            seen_requests.add(request_fingerprint)
            accepted_tasks.append(task)
            accepted_trajectories.append(trajectory)
            reports.append(report)

        leakage = audit_split_leakage(accepted_tasks)
        if not leakage.passed:
            for task in accepted_tasks:
                rejected.append(RejectedCandidate(task.task_id, "leakage", "split_leakage", "accepted batch failed split leakage audit", task.to_dict()["lineage"]["generator_version"], candidate_task_id=task.task_id))
            accepted_tasks, accepted_trajectories, reports = [], [], []

        failures = dict(sorted(Counter(f"{item.category}:{item.code}" for item in rejected).items()))
        manifest = {
            "schema_version": 1,
            "pipeline_version": "1",
            "prompt_version": PROMPT_VERSION,
            "provider": asdict(capabilities),
            "source_tasks": len(source_tasks),
            "accepted": len(accepted_tasks),
            "rejected": len(rejected),
            "failure_classifications": failures,
            "leakage_audit": leakage.to_dict(),
            "generation_requests": len(generation_records),
        }
        return ProviderPipelineResult(tuple(accepted_tasks), tuple(accepted_trajectories), tuple(reports), tuple(rejected), tuple(generation_records), manifest)

    def run_and_write(self, source_tasks: list[TaskSpec], output_dir: str | Path, *, exporters: tuple[str, ...] = ("generic_messages", "openai_chat")) -> dict[str, Any]:
        result = self.run(source_tasks)
        output = Path(output_dir)
        files: dict[str, str] = {
            "accepted_tasks.jsonl": _jsonl([item.to_dict() for item in result.accepted_tasks]),
            "accepted_trajectories.jsonl": _jsonl([item.to_dict() for item in result.accepted_trajectories]),
            "verification.jsonl": _jsonl([item.to_dict() for item in result.verification_reports]),
            "rejected.jsonl": _jsonl([item.to_dict() for item in result.rejected]),
            "generation_records.jsonl": _jsonl(list(result.generation_records)),
        }
        task_by_id = {task.task_id: task for task in result.accepted_tasks}
        for exporter_name in exporters:
            exporter = get_exporter(exporter_name)
            records = [exporter.export(task_by_id[item.task_id], item) for item in result.accepted_trajectories]
            files[f"sft_{exporter_name}.jsonl"] = _jsonl(records)
        for name, content in files.items():
            _atomic_write(output / name, content)
        manifest = dict(result.manifest)
        manifest["files"] = {name: {"records": len(content.splitlines()), "sha256": _sha256(content)} for name, content in sorted(files.items())}
        _atomic_write(output / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        return manifest
