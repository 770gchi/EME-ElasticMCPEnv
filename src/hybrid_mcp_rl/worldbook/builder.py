"""Deterministic trace-to-worldbook candidate construction and evaluation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

from hybrid_mcp_rl.traces.delta import extract_transitions
from hybrid_mcp_rl.traces.models import EpisodeTrace, Observation
from hybrid_mcp_rl.worldbook.models import WorldbookRule


@dataclass(frozen=True, slots=True)
class BuildConfig:
    min_evidence: int = 2
    numeric_preconditions: tuple[str, ...] = ("days_since_delivery", "total")
    categorical_preconditions: tuple[str, ...] = ("status", "refunded")


@dataclass(frozen=True, slots=True)
class TraceExample:
    evidence_id: str
    episode_id: str
    tool: str
    arguments: dict[str, Any]
    order_state: dict[str, Any]
    ok: bool
    error_code: str | None
    response: dict[str, Any]
    state_effect: dict[str, Any]
    transition_supported: bool

    def signature(self) -> str:
        value = {
            "ok": self.ok,
            "error_code": self.error_code,
            "response_status": self.response.get("status"),
            "state_effect": self.state_effect,
        }
        return _canonical_hash(value)


@dataclass(frozen=True, slots=True)
class WorldbookBuildResult:
    package: dict[str, Any]
    report: dict[str, Any]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode()).hexdigest()


def _stable_response(examples: list[TraceExample]) -> dict[str, Any]:
    if not examples:
        return {}
    keys = set.intersection(*(set(example.response) for example in examples)) if examples else set()
    return {key: examples[0].response[key] for key in sorted(keys) if all(example.response[key] == examples[0].response[key] for example in examples)}


def _order_effect(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    ignored = {"version"}
    return {key: after.get(key) for key in sorted(before.keys() | after.keys()) if key not in ignored and before.get(key) != after.get(key)}


def examples_from_traces(traces: list[EpisodeTrace]) -> list[TraceExample]:
    examples: list[TraceExample] = []
    for trace in traces:
        actions: dict[str, Any] = {}
        for event in trace.events:
            if event.kind == "action":
                actions[event.content.get("call_id")] = event
                continue
            if event.kind != "observation":
                continue
            observation = Observation.from_dict(event.content)
            action = actions.get(observation.call_id)
            if action is None:
                continue
            arguments = action.content["arguments"]
            order_id = arguments.get("order_id")
            order_state: dict[str, Any] = {}
            state_effect: dict[str, Any] = {}
            transition_supported = observation.state_before is not None and observation.state_after is not None
            if transition_supported:
                before_order = observation.state_before.get("orders", {}).get(order_id, {})
                after_order = observation.state_after.get("orders", {}).get(order_id, {})
                order_state = before_order
                if before_order and after_order:
                    state_effect = _order_effect(before_order, after_order)
                # Validate that snapshots can be expressed in the canonical transition schema.
                extract_transitions(observation.state_before, observation.state_after)
            else:
                order_state = observation.metadata.get("legacy_state", {})
            evidence_id = event.evidence_id or action.evidence_id or event.event_id
            examples.append(
                TraceExample(
                    evidence_id=evidence_id,
                    episode_id=trace.episode_id,
                    tool=action.content["tool_name"],
                    arguments=arguments,
                    order_state=order_state,
                    ok=observation.ok,
                    error_code=observation.error.get("code") if observation.error else None,
                    response=observation.data,
                    state_effect=state_effect,
                    transition_supported=transition_supported,
                )
            )
    return examples


def _preconditions(examples: list[TraceExample], config: BuildConfig) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in config.categorical_preconditions:
        values = {example.order_state.get(field) for example in examples}
        if len(values) == 1 and None not in values:
            result[field] = values.pop()
    for field in config.numeric_preconditions:
        values = [example.order_state.get(field) for example in examples]
        if values and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            result[f"max_{field}"] = max(values)
    return result


def _matches(preconditions: dict[str, Any], example: TraceExample) -> bool:
    return WorldbookRule("candidate", example.tool, preconditions, {}, {}, (), 0).matches(example.order_state)


def build_worldbook(
    train_traces: list[EpisodeTrace],
    held_out_traces: list[EpisodeTrace] | None = None,
    *,
    config: BuildConfig | None = None,
    source_hashes: dict[str, str] | None = None,
) -> WorldbookBuildResult:
    config = config or BuildConfig()
    train = examples_from_traces(train_traces)
    held_out = examples_from_traces(held_out_traces or [])
    grouped: dict[tuple[str, str, tuple[tuple[str, Any], ...]], list[TraceExample]] = {}
    for example in train:
        categorical = tuple((field, example.order_state.get(field)) for field in config.categorical_preconditions)
        grouped.setdefault((example.tool, example.signature(), categorical), []).append(example)

    candidates: list[dict[str, Any]] = []
    signatures: dict[str, str] = {}
    for (tool, signature, _), supporting in sorted(grouped.items(), key=lambda item: str(item[0])):
        preconditions = _preconditions(supporting, config)
        matching_train = [example for example in train if example.tool == tool and _matches(preconditions, example)]
        conflicts = [example for example in matching_train if example.signature() != signature]
        transition_support = sum(example.transition_supported for example in supporting)
        support = len(supporting)
        empirical = support / (support + len(conflicts))
        executable = transition_support == support and all(example.ok for example in supporting) and bool(supporting[0].state_effect)
        evidence_factor = min(1.0, transition_support / config.min_evidence) if config.min_evidence and executable else float(executable)
        base_confidence = empirical * evidence_factor
        matching_held_out = [example for example in held_out if example.tool == tool and _matches(preconditions, example)]
        correct_held_out = sum(example.signature() == signature for example in matching_held_out)
        held_out_accuracy = correct_held_out / len(matching_held_out) if matching_held_out else None
        confidence = base_confidence * held_out_accuracy if held_out_accuracy is not None else base_confidence
        response_template = _stable_response(supporting)
        rule_core = {
            "tool": tool,
            "preconditions": preconditions,
            "state_effect": supporting[0].state_effect if transition_support == support else {},
            "response_template": response_template,
        }
        rule_id = f"candidate-{tool}-{_canonical_hash(rule_core)[:12]}"
        candidate = {
            "rule_id": rule_id,
            **rule_core,
            "evidence_ids": sorted({example.evidence_id for example in supporting}),
            "confidence": round(confidence, 6),
            "executable": executable,
            "statistics": {
                "support": support,
                "conflict": len(conflicts),
                "transition_support": transition_support,
                "train_matches": len(matching_train),
                "held_out_matches": len(matching_held_out),
                "held_out_accuracy": held_out_accuracy,
            },
        }
        candidates.append(candidate)
        signatures[rule_id] = signature

    overlaps: list[dict[str, Any]] = []
    all_examples = [*train, *held_out]
    for example in all_examples:
        matching = [rule for rule in candidates if rule["tool"] == example.tool and _matches(rule["preconditions"], example)]
        signature_set = {signatures[rule["rule_id"]] for rule in matching}
        if len(matching) > 1 and len(signature_set) > 1:
            overlaps.append({"evidence_id": example.evidence_id, "rule_ids": sorted(rule["rule_id"] for rule in matching)})

    rules_for_hash = [{key: value for key, value in rule.items()} for rule in candidates]
    manifest_core = {
        "schema_version": 1,
        "status": "candidate",
        "build_config": asdict(config),
        "source_hashes": source_hashes or {},
        "train_episodes": len(train_traces),
        "held_out_episodes": len(held_out_traces or []),
        "rules": rules_for_hash,
    }
    content_hash = _canonical_hash(manifest_core)
    manifest = {key: value for key, value in manifest_core.items() if key != "rules"}
    manifest["content_hash"] = content_hash
    package = {"manifest": manifest, "rules": candidates}
    report = {
        "train_examples": len(train),
        "held_out_examples": len(held_out),
        "rule_count": len(candidates),
        "executable_rule_count": sum(rule["executable"] and rule["confidence"] > 0 for rule in candidates),
        "overlap_conflicts": overlaps,
        "coverage": sum(any(rule["tool"] == example.tool and _matches(rule["preconditions"], example) for rule in candidates) for example in held_out) / len(held_out) if held_out else None,
    }
    return WorldbookBuildResult(package, report)


def hash_file(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()

