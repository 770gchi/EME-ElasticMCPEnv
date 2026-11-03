"""Simulator/reference comparison and append-only JSONL calibration records."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

from hybrid_mcp_rl.common.models import ToolCall, ToolResult
from hybrid_mcp_rl.common.redaction import Redactor
from .aggregate import aggregate_records
from .diff import has_diff, response_diff, transition_diff
from .models import CalibrationRecord, CalibrationVersions


class CalibrationLogger:
    def __init__(self, path: str | Path | None = None, redactor: Redactor | None = None) -> None:
        self.path = Path(path) if path else None
        self.redactor = redactor or Redactor()
        self.records: list[dict[str, Any]] = []

    def compare(
        self,
        call: ToolCall,
        candidate: ToolResult | None,
        sandbox: ToolResult,
        *,
        route_decision: dict[str, Any] | None = None,
        versions: CalibrationVersions | None = None,
    ) -> dict[str, Any]:
        differences: list[str] = []
        classifications: set[str] = set()
        response_changes = response_diff(candidate.data, sandbox.data) if candidate else {"missing_from_sandbox": {}, "unexpected_from_sandbox": {}, "changed": {}}
        transition_changes = transition_diff(candidate, sandbox)
        if candidate is None:
            differences.append("no_simulator_candidate")
            classifications.add("missing_rule")
        else:
            if candidate.ok != sandbox.ok:
                differences.append("success_mismatch")
                classifications.add("outcome_mismatch")
                if candidate.ok and not sandbox.ok:
                    classifications.update({"overbroad_rule", "wrong_precondition"})
                elif not candidate.ok and sandbox.ok:
                    classifications.add("missing_rule")
            if has_diff(response_changes):
                differences.append("key_fields_mismatch")
                classifications.add("response_contract_mismatch")
            if candidate.error and sandbox.error and candidate.error.get("code") != sandbox.error.get("code"):
                differences.append("error_code_mismatch")
                classifications.add("error_code_mismatch")
        if has_diff(transition_changes):
            differences.append("state_change_mismatch")
            if candidate is not None:
                classifications.add("wrong_state_effect")
        if sandbox.error and sandbox.error.get("code") in {"timeout", "transient_error", "sandbox_unavailable", "circuit_open"}:
            classifications.add("sandbox_failure")

        versions = versions or CalibrationVersions(1, 0, "unknown", "unknown", "unknown", "unknown")
        record_id_source = f"{call.episode_id}:{call.call_id}:{versions.worldbook}:{versions.sandbox_adapter}:{versions.sandbox_adapter_version}"
        record_id = "cal-" + hashlib.sha256(record_id_source.encode()).hexdigest()[:20]
        record = CalibrationRecord(
            record_id=record_id,
            episode_id=call.episode_id,
            call_id=call.call_id or "unknown",
            tool_call=call.to_dict(),
            route_decision=route_decision,
            versions=versions,
            simulator_candidate=candidate.to_dict() if candidate else None,
            sandbox_result=sandbox.to_dict(),
            differences=tuple(differences),
            classifications=tuple(sorted(classifications)),
            response_diff=response_changes,
            transition_diff=transition_changes,
            is_mismatch=bool(classifications),
        ).to_dict()
        record = self.redactor.redact(record)
        self.records.append(record)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def summary(self) -> dict[str, Any]:
        return aggregate_records(self.records)

