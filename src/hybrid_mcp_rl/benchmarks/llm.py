"""Structured LLM world-model baselines with explicit information boundaries."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from hybrid_mcp_rl.data_generation.provider import GenerationRequest, ProviderError, TextProvider
from hybrid_mcp_rl.traces.models import Observation

from .baselines import RetrievalBaseline
from .models import ReconstructionCase, ReconstructionInput, ReconstructionPrediction
from .worldbook import DeterministicWorldbookBaseline


LLM_WORLD_MODEL_PROMPT_VERSION = "reconstruction-world-model-v1"
_MISSING = object()


def _state_patch(before: Any, after: Any, path: tuple[str | int, ...] = ()) -> list[dict[str, Any]]:
    if isinstance(before, dict) and isinstance(after, dict):
        operations: list[dict[str, Any]] = []
        for key in sorted(set(before) | set(after)):
            if key not in after:
                operations.append({"op": "delete", "path": [*path, key]})
            elif key not in before:
                operations.append({"op": "set", "path": [*path, key], "value": after[key]})
            else:
                operations.extend(_state_patch(before[key], after[key], (*path, key)))
        return operations
    if before == after:
        return []
    return [{"op": "set", "path": list(path), "value": after}]


def _apply_state_patch(state_before: dict[str, Any] | None, operations: Any) -> dict[str, Any]:
    if not isinstance(operations, list) or len(operations) > 128:
        raise ValueError("invalid_schema:state_patch")
    result = deepcopy(state_before) if state_before is not None else {}
    for operation in operations:
        if not isinstance(operation, dict) or set(operation) - {"op", "path", "value"}:
            raise ValueError("invalid_schema:state_patch_operation")
        op, path = operation.get("op"), operation.get("path")
        if op not in {"set", "delete"} or not isinstance(path, list) or not path:
            raise ValueError("invalid_schema:state_patch_operation")
        if any(isinstance(part, bool) or not isinstance(part, (str, int)) for part in path):
            raise ValueError("invalid_schema:state_patch_path")
        if not isinstance(path[0], str) or path[0] not in result:
            raise ValueError("unsafe_state_patch:top_level")
        parent: Any = result
        for part in path[:-1]:
            if isinstance(parent, dict) and isinstance(part, str) and part in parent:
                parent = parent[part]
            elif isinstance(parent, list) and isinstance(part, int) and 0 <= part < len(parent):
                parent = parent[part]
            else:
                raise ValueError("unsafe_state_patch:path")
        leaf = path[-1]
        if isinstance(parent, dict) and isinstance(leaf, str):
            if op == "set":
                if "value" not in operation:
                    raise ValueError("invalid_schema:state_patch_value")
                parent[leaf] = operation["value"]
            elif leaf in parent:
                del parent[leaf]
            else:
                raise ValueError("unsafe_state_patch:delete")
        elif isinstance(parent, list) and isinstance(leaf, int) and 0 <= leaf < len(parent):
            if op == "set":
                if "value" not in operation:
                    raise ValueError("invalid_schema:state_patch_value")
                parent[leaf] = operation["value"]
            else:
                del parent[leaf]
        else:
            raise ValueError("unsafe_state_patch:path")
    return result


@dataclass(frozen=True, slots=True)
class LLMWorldModelConfig:
    mode: Literal["direct", "trace_rag", "worldbook"]
    environment_description: str
    model: str | None = None
    temperature: float = 0.0
    max_tokens: int = 8192
    timeout_seconds: float = 90.0
    top_k: int = 1
    max_prompt_chars: int = 200_000
    max_repairs: int = 1

    def __post_init__(self) -> None:
        if self.mode not in {"direct", "trace_rag", "worldbook"}:
            raise ValueError(f"unsupported world-model mode: {self.mode}")
        if not self.environment_description.strip():
            raise ValueError("environment_description is required")
        if self.top_k < 0 or self.max_tokens < 1 or self.timeout_seconds <= 0 or self.max_prompt_chars < 1000:
            raise ValueError("invalid world-model generation limits")
        if self.max_repairs not in {0, 1}:
            raise ValueError("max_repairs must be 0 or 1")


class StructuredLLMWorldModelBaseline:
    def __init__(self, provider: TextProvider, build_cases: list[ReconstructionCase], config: LLMWorldModelConfig) -> None:
        self.provider = provider
        self.config = config
        self.name = f"llm_{config.mode}"
        self.retrieval = RetrievalBaseline(build_cases, min_score=0.0) if config.mode == "trace_rag" else None
        self.worldbook = DeterministicWorldbookBaseline(build_cases) if config.mode == "worldbook" else None
        self.generation_records: list[dict[str, Any]] = []

    def _environment_context(self, query: ReconstructionInput) -> str | dict[str, Any]:
        """Select the current tool from an exported contract without changing policy."""

        try:
            contract = json.loads(self.config.environment_description)
        except json.JSONDecodeError:
            return self.config.environment_description
        if not isinstance(contract, dict) or not isinstance(contract.get("tools"), dict):
            return contract
        return {
            "domain": contract.get("domain"),
            "policy": contract.get("policy"),
            "tool": contract["tools"].get(query.tool_name),
        }

    @staticmethod
    def _trace_example(case: ReconstructionCase, score: float) -> dict[str, Any]:
        return {
            "similarity": round(score, 6),
            "action": {"tool_name": case.input.tool_name, "arguments": case.input.arguments},
            "state_before": case.reference.state_before,
            "reference_observation": {
                "ok": case.reference.ok,
                "data": case.reference.data,
                "error": case.reference.error,
                "state_patch": _state_patch(case.reference.state_before, case.reference.state_after),
            },
            "evidence_id": case.evidence_id,
        }

    def _knowledge(self, query: ReconstructionInput) -> tuple[str, list[tuple[dict[str, Any], tuple[str, ...]]]]:
        if self.config.mode == "direct":
            return "NONE", []
        if self.config.mode == "trace_rag":
            assert self.retrieval is not None
            neighbors = self.retrieval.neighbors(query, self.config.top_k)
            examples = [
                (
                    self._trace_example(neighbor.case, neighbor.score),
                    (neighbor.case.evidence_id or neighbor.case.input.case_id,),
                )
                for neighbor in neighbors
            ]
            return "BUILD_TRACE_EXAMPLES", examples
        assert self.worldbook is not None
        rules = [rule for rule in self.worldbook.worldbook.report()["rules"] if rule["tool_name"] == query.tool_name]
        return "INDUCED_WORLDBOOK_RULES", [
            ({key: value for key, value in rule.items() if key != "evidence_ids"}, tuple(rule["evidence_ids"]))
            for rule in rules
        ]

    def _prompt(self, query: ReconstructionInput) -> tuple[str | None, tuple[str, ...], str | None]:
        knowledge_name, knowledge_items = self._knowledge(query)
        payload = {
            "prompt_version": LLM_WORLD_MODEL_PROMPT_VERSION,
            "task": "Predict exactly one environment observation and resulting state for the supplied tool action.",
            "environment_description": self._environment_context(query),
            "input": {
                "tool_name": query.tool_name,
                "arguments": query.arguments,
                "state_before": query.state_before,
                "history": list(query.history),
            },
            "knowledge_type": knowledge_name,
            "knowledge": [],
            "output_contract": {
                "ok": "boolean",
                "data": "JSON object",
                "error": "null when ok=true; otherwise object with a string code",
                "state_patch": "array of {op: set|delete, path: [string|integer, ...], value: JSON value for set}; [] means no state change",
                "confidence": "optional number from 0 to 1; diagnostic only",
            },
            "constraints": [
                "Return one JSON object only.",
                "Do not invent entities absent from state_before, arguments, history, or supplied knowledge.",
                "A failed or read-only action must preserve state unless the supplied evidence explicitly demonstrates otherwise.",
                "state_patch paths must start at an existing state_before top-level key and contain only changed values.",
                "data contains only the predicted tool return, never reasoning or a copy of the environment description.",
            ],
        }
        selected_evidence: list[str] = []
        for item, item_evidence in knowledge_items:
            payload["knowledge"].append(item)
            prompt = json.dumps(payload, ensure_ascii=False, sort_keys=True)
            if len(prompt) > self.config.max_prompt_chars:
                payload["knowledge"].pop()
                break
            selected_evidence.extend(item_evidence)
        prompt = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if len(prompt) > self.config.max_prompt_chars:
            return None, tuple(selected_evidence), "prompt_budget_exceeded"
        return prompt, tuple(dict.fromkeys(selected_evidence)), None

    @staticmethod
    def _parse(text: str, state_before: dict[str, Any] | None) -> tuple[bool, dict[str, Any], dict[str, Any] | None, dict[str, Any], float | None]:
        try:
            value = json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"invalid_constant:{value}")))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid_json:{exc.msg}") from exc
        if not isinstance(value, dict) or not isinstance(value.get("ok"), bool):
            raise ValueError("invalid_schema:ok")
        if set(value) - {"ok", "data", "error", "state_patch", "confidence"}:
            raise ValueError("invalid_schema:unexpected_fields")
        data, error = value.get("data"), value.get("error")
        if not isinstance(data, dict) or "state_patch" not in value:
            raise ValueError("invalid_schema:data_or_state_patch")
        state_after = _apply_state_patch(state_before, value["state_patch"])
        if value["ok"] and error is not None:
            raise ValueError("invalid_schema:successful_error")
        if not value["ok"] and (not isinstance(error, dict) or not isinstance(error.get("code"), str)):
            raise ValueError("invalid_schema:failed_error")
        confidence = value.get("confidence")
        if confidence is not None and (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("invalid_schema:confidence")
        return value["ok"], data, error, state_after, float(confidence) if confidence is not None else None

    def _repair_request(self, response_text: str, error: str) -> GenerationRequest | None:
        payload = {
            "prompt_version": LLM_WORLD_MODEL_PROMPT_VERSION,
            "task": "Repair the candidate into one valid JSON object without adding explanation or changing its intended prediction.",
            "validation_error": error,
            "candidate": response_text,
            "required_keys": ["ok", "data", "error", "state_patch"],
            "optional_keys": ["confidence"],
        }
        prompt = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        if len(prompt) > self.config.max_prompt_chars:
            return None
        return GenerationRequest(
            prompt=prompt,
            model=self.config.model,
            temperature=0.0,
            max_tokens=self.config.max_tokens,
            response_format="json_object",
            timeout_seconds=self.config.timeout_seconds,
        )

    def _provider_response(self, query: ReconstructionInput, request: GenerationRequest, attempt_kind: str):
        try:
            return self.provider.generate(request)
        except ProviderError as exc:
            self.generation_records.append(
                {
                    "case_id": query.case_id,
                    "prompt_hash": request.prompt_hash,
                    "attempt_kind": attempt_kind,
                    "accepted": False,
                    "error": f"provider_{exc.category}",
                    "provider": None,
                }
            )
            return None

    def predict(self, query: ReconstructionInput) -> ReconstructionPrediction:
        prompt, evidence, prompt_error = self._prompt(query)
        if prompt is None:
            self.generation_records.append(
                {"case_id": query.case_id, "prompt_hash": None, "accepted": False, "error": prompt_error or "prompt_error", "provider": None}
            )
            return ReconstructionPrediction.abstain(prompt_error or "prompt_error")
        request = GenerationRequest(
            prompt=prompt,
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            response_format="json_object",
            timeout_seconds=self.config.timeout_seconds,
        )
        original_prompt_hash = request.prompt_hash
        final_error = "invalid_response"
        for attempt in range(self.config.max_repairs + 1):
            attempt_kind = "initial" if attempt == 0 else "repair"
            response = self._provider_response(query, request, attempt_kind)
            if response is None:
                return ReconstructionPrediction.abstain(self.generation_records[-1]["error"])
            try:
                ok, data, error, state_after, self_reported_confidence = self._parse(response.text, query.state_before)
            except ValueError as exc:
                final_error = str(exc)
                self.generation_records.append(
                    {
                        "case_id": query.case_id,
                        "prompt_hash": request.prompt_hash,
                        "attempt_kind": attempt_kind,
                        "accepted": False,
                        "error": final_error,
                        "provider": response.to_dict(),
                    }
                )
                if attempt == self.config.max_repairs:
                    return ReconstructionPrediction.abstain(final_error)
                repair = self._repair_request(response.text, final_error)
                if repair is None:
                    return ReconstructionPrediction.abstain("repair_prompt_budget_exceeded")
                request = repair
                continue
            self.generation_records.append(
                {
                    "case_id": query.case_id,
                    "prompt_hash": request.prompt_hash,
                    "attempt_kind": attempt_kind,
                    "accepted": True,
                    "provider": response.to_dict(),
                    "self_reported_confidence": self_reported_confidence,
                }
            )
            break
        return ReconstructionPrediction(
            True,
            Observation(
                query.call_id,
                ok,
                data,
                error,
                query.state_before,
                state_after,
                {"predicted_by": self.name, "prompt_hash": request.prompt_hash, "original_prompt_hash": original_prompt_hash},
            ),
            self_reported_confidence if self_reported_confidence is not None else 0.5,
            evidence,
            {
                "prompt_hash": request.prompt_hash,
                "original_prompt_hash": original_prompt_hash,
                "repair_count": int(request.prompt_hash != original_prompt_hash),
                "self_reported_confidence": self_reported_confidence,
            },
        )

    def generation_summary(self) -> dict[str, Any]:
        provider_records = [record["provider"] for record in self.generation_records if record["provider"] is not None]
        return {
            "mode": self.config.mode,
            "requests": len(self.generation_records),
            "accepted": sum(record["accepted"] for record in self.generation_records),
            "provider_calls": len(provider_records),
            "cache_hits": sum(bool(record.get("cache_hit")) for record in provider_records),
            "live_provider_responses": sum(not bool(record.get("cache_hit")) for record in provider_records),
            "provider_errors": sum(str(record.get("error", "")).startswith("provider_") for record in self.generation_records),
            "input_tokens": sum(record["usage"]["input_tokens"] for record in provider_records),
            "output_tokens": sum(record["usage"]["output_tokens"] for record in provider_records),
            "latency_ms": sum(record["latency_ms"] for record in provider_records),
            "records": self.generation_records,
        }
