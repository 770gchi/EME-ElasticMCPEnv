"""Generic deterministic rule induction for structured tool traces.

The inducer deliberately handles only behavior it can express as auditable
conditions, response templates, and state patches. It abstains when a patch cannot
be applied safely; it is not an LLM world model and does not invent observations.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Literal


_MISSING = object()
_UNAVAILABLE = object()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _values_equal(left: Any, right: Any) -> bool:
    if left is _MISSING or right is _MISSING or left is _UNAVAILABLE or right is _UNAVAILABLE:
        return left is right
    return _canonical(left) == _canonical(right)


def _hash(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class InductionConfig:
    min_support: int = 2
    min_confidence: float = 0.8
    max_categorical_values: int = 12
    max_categorical_ratio: float = 0.5
    entity_collections: tuple[str, ...] = ("orders", "users", "products", "refunds", "coupon_ledger")
    ignored_feature_terms: tuple[str, ...] = ("_id", "_ids", "email", "name", "address", "zip", "reason", "expression")


@dataclass(frozen=True, slots=True)
class InductionExample:
    evidence_id: str
    tool_name: str
    arguments: dict[str, Any]
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    ok: bool
    data: dict[str, Any]
    error: dict[str, Any] | None = None
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ValueTemplate:
    kind: Literal["literal", "argument", "state_after", "entity_state", "call_id", "object"]
    value: Any = None
    path: str | None = None
    fields: tuple[tuple[str, "ValueTemplate"], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {"kind": self.kind}
        if self.kind == "literal":
            value["value"] = self.value
        elif self.kind in {"argument", "state_after", "entity_state"}:
            value["path"] = self.path
        elif self.kind == "object":
            value["fields"] = {key: template.to_dict() for key, template in self.fields}
        return value


@dataclass(frozen=True, slots=True)
class StateEffectTemplate:
    path: str
    operation: Literal["set", "delete"]
    value: ValueTemplate | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"path": self.path, "operation": self.operation}
        if self.value is not None:
            result["value"] = self.value.to_dict()
        return result


@dataclass(frozen=True, slots=True)
class InducedRule:
    rule_id: str
    tool_name: str
    conditions: tuple[tuple[str, Any], ...]
    ok: bool
    error_code: str | None
    error_message: str | None
    response_template: ValueTemplate
    state_effects: tuple[StateEffectTemplate, ...]
    evidence_ids: tuple[str, ...]
    support: int
    conflicts: int
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            # A bounded interval requires two predicates on the same feature.
            # Serializing conditions as a mapping would silently discard one.
            "conditions": [
                {"path": path, "expected": deepcopy(expected)}
                for path, expected in self.conditions
            ],
            "response_template": self.response_template.to_dict(),
            "state_effects": [effect.to_dict() for effect in self.state_effects],
        }


@dataclass(frozen=True, slots=True)
class InductionPrediction:
    supported: bool
    ok: bool = False
    data: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    state_after: dict[str, Any] | None = None
    confidence: float = 0.0
    evidence_ids: tuple[str, ...] = ()
    rule_id: str | None = None
    support: int = 0
    reason: str | None = None

    @classmethod
    def abstain(cls, reason: str) -> "InductionPrediction":
        return cls(False, reason=reason)


def _normalize_path(path: tuple[str, ...], collections: tuple[str, ...]) -> tuple[str, ...]:
    if len(path) >= 2 and path[0] in collections:
        return (path[0], "*", *path[2:])
    return path


def _collect_nodes(value: Any, *, collections: tuple[str, ...] = (), path: tuple[str, ...] = ()) -> dict[str, list[Any]]:
    result: dict[str, list[Any]] = {}
    normalized = _normalize_path(path, collections)
    if path:
        result.setdefault(".".join(normalized), []).append(value)
    if isinstance(value, dict):
        for key, child in value.items():
            child_nodes = _collect_nodes(child, collections=collections, path=(*path, str(key)))
            for node_path, values in child_nodes.items():
                result.setdefault(node_path, []).extend(values)
    return result


def _unambiguous_nodes(value: Any, collections: tuple[str, ...] = ()) -> dict[str, Any]:
    nodes = _collect_nodes(value, collections=collections)
    return {path: values[0] for path, values in nodes.items() if all(_values_equal(item, values[0]) for item in values)}


def _error_code(error: dict[str, Any] | None) -> str | None:
    return str(error.get("code")) if error and error.get("code") is not None else None


def _entity_state_nodes(
    arguments: dict[str, Any],
    state: dict[str, Any],
    collections: tuple[str, ...],
) -> dict[str, Any]:
    nodes: dict[str, Any] = {}
    for argument_name, entity_id in arguments.items():
        if not argument_name.endswith("_id") or not isinstance(entity_id, str):
            continue
        for collection in collections:
            entities = state.get(collection)
            if not isinstance(entities, dict) or not isinstance(entities.get(entity_id), dict):
                continue
            for path, value in _unambiguous_nodes(entities[entity_id]).items():
                nodes[f"{collection}|{argument_name}|{path}"] = value
    return nodes


def _effect_value_template(
    value: Any,
    arguments: dict[str, Any],
    call_id: str | None,
    state_before: dict[str, Any],
    config: InductionConfig,
) -> ValueTemplate:
    if call_id is not None and _values_equal(value, call_id):
        return ValueTemplate("call_id")
    for path, candidate in sorted(_unambiguous_nodes(arguments).items()):
        if _values_equal(candidate, value):
            return ValueTemplate("argument", path=path)
    for path, candidate in sorted(_entity_state_nodes(arguments, state_before, config.entity_collections).items()):
        if _values_equal(candidate, value):
            return ValueTemplate("entity_state", path=path)
    if isinstance(value, dict):
        return ValueTemplate(
            "object",
            fields=tuple(
                (key, _effect_value_template(child, arguments, call_id, state_before, config))
                for key, child in sorted(value.items())
            ),
        )
    return ValueTemplate("literal", value=deepcopy(value))


def _state_effects(example: InductionExample, config: InductionConfig) -> tuple[StateEffectTemplate, ...]:
    effects: list[StateEffectTemplate] = []

    def visit(before: Any, after: Any, path: tuple[str, ...]) -> None:
        if isinstance(before, dict) and isinstance(after, dict):
            for key in sorted(set(before) | set(after)):
                visit(before.get(key, _MISSING), after.get(key, _MISSING), (*path, str(key)))
            return
        if _values_equal(before, after):
            return
        normalized = ".".join(_normalize_path(path, config.entity_collections))
        if after is _MISSING:
            effects.append(StateEffectTemplate(normalized, "delete"))
        else:
            effects.append(
                StateEffectTemplate(
                    normalized,
                    "set",
                    _effect_value_template(
                        after,
                        example.arguments,
                        example.call_id,
                        example.state_before,
                        config,
                    ),
                )
            )

    visit(example.state_before, example.state_after, ())
    return tuple(effects)


def _outcome_signature(example: InductionExample, config: InductionConfig) -> str:
    return _canonical(
        {
            "ok": example.ok,
            "error_code": _error_code(example.error),
            "state_effects": [effect.to_dict() for effect in _state_effects(example, config)],
        }
    )


def _feature_map(example: InductionExample, config: InductionConfig) -> dict[str, Any]:
    features: dict[str, Any] = {}
    for key in sorted(example.arguments):
        features[f"arguments.__present__.{key}"] = True
    for collection in config.entity_collections:
        value = example.state_before.get(collection)
        if isinstance(value, dict):
            features[f"state.__present__.{collection}"] = bool(value)
    sources = {
        "arguments": _unambiguous_nodes(example.arguments),
        "state": _unambiguous_nodes(example.state_before, config.entity_collections),
    }
    for source, nodes in sources.items():
        for path, value in nodes.items():
            full_path = f"{source}.{path}"
            lowered = full_path.lower()
            segments = lowered.split(".")
            if source == "arguments" and any(segment in {"city", "country", "state", "postal_code"} for segment in segments):
                continue
            identity_path = any(
                segment in {"id", "ids"}
                or segment.endswith("_id")
                or segment.endswith("_ids")
                or segment.isdigit()
                or re.fullmatch(r"(?:credit_card|gift_card|paypal)_\d+", segment) is not None
                or segment.startswith("#")
                for segment in segments
            )
            if identity_path or any(term in lowered for term in config.ignored_feature_terms):
                continue
            if isinstance(value, (str, bool, int, float)) or value is None:
                features[full_path] = value
    for argument_name, entity_id in example.arguments.items():
        if not argument_name.endswith("_id") or not isinstance(entity_id, str):
            continue
        for collection in config.entity_collections:
            entities = example.state_before.get(collection)
            if not isinstance(entities, dict):
                continue
            features[f"entity.__present__.{collection}|{argument_name}"] = entity_id in entities
    for encoded_path, value in _entity_state_nodes(example.arguments, example.state_before, config.entity_collections).items():
        child_path = encoded_path.split("|", 2)[2]
        lowered = child_path.lower()
        segments = lowered.split(".")
        identity_path = any(
            segment in {"id", "ids"}
            or segment.endswith("_id")
            or segment.endswith("_ids")
            for segment in segments
        )
        if identity_path or any(term in lowered for term in config.ignored_feature_terms):
            continue
        if isinstance(value, (str, bool, int, float)) or value is None:
            features[f"entity.{encoded_path}"] = value
    return features


def _condition_matches(features: dict[str, Any], path: str, expected: Any) -> bool:
    actual = features.get(path, _MISSING)
    if isinstance(expected, dict) and expected.get("operator") == "le":
        threshold = expected.get("value")
        target = expected.get("expected")
        if (
            not isinstance(target, bool)
            or isinstance(actual, bool)
            or not isinstance(actual, (int, float))
            or isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
        ):
            return False
        return (float(actual) <= float(threshold)) is target
    return actual == expected


def _infer_value_template(values: list[Any], examples: list[InductionExample], config: InductionConfig) -> ValueTemplate | object:
    argument_nodes = [_unambiguous_nodes(example.arguments) for example in examples]
    common_argument_paths = set.intersection(*(set(nodes) for nodes in argument_nodes)) if argument_nodes else set()
    for path in sorted(common_argument_paths):
        if all(_values_equal(nodes[path], value) for nodes, value in zip(argument_nodes, values, strict=True)):
            return ValueTemplate("argument", path=path)

    if values and isinstance(values[0], (dict, list)) and not values[0] and all(
        _values_equal(value, values[0]) for value in values
    ):
        return ValueTemplate("literal", value=deepcopy(values[0]))

    state_nodes = [_unambiguous_nodes(example.state_after, config.entity_collections) for example in examples]
    common_state_paths = set.intersection(*(set(nodes) for nodes in state_nodes)) if state_nodes else set()
    for path in sorted(common_state_paths):
        if all(_values_equal(nodes[path], value) for nodes, value in zip(state_nodes, values, strict=True)):
            return ValueTemplate("state_after", path=path)

    entity_nodes = [_entity_state_nodes(example.arguments, example.state_after, config.entity_collections) for example in examples]
    common_entity_paths = set.intersection(*(set(nodes) for nodes in entity_nodes)) if entity_nodes else set()
    for path in sorted(common_entity_paths):
        if all(_values_equal(nodes[path], value) for nodes, value in zip(entity_nodes, values, strict=True)):
            return ValueTemplate("entity_state", path=path)

    if all(_values_equal(value, values[0]) for value in values):
        return ValueTemplate("literal", value=deepcopy(values[0]))
    if all(isinstance(value, dict) for value in values):
        common_keys = set.intersection(*(set(value) for value in values)) if values else set()
        fields: list[tuple[str, ValueTemplate]] = []
        for key in sorted(common_keys):
            child = _infer_value_template([value[key] for value in values], examples, config)
            if child is not _UNAVAILABLE:
                fields.append((key, child))
        if fields or all(not value for value in values):
            return ValueTemplate("object", fields=tuple(fields))
        return _UNAVAILABLE
    return _UNAVAILABLE


def _render(
    template: ValueTemplate,
    arguments: dict[str, Any],
    state_after: dict[str, Any],
    config: InductionConfig,
    call_id: str | None = None,
) -> Any | object:
    if template.kind == "literal":
        return deepcopy(template.value)
    if template.kind == "call_id":
        return call_id if call_id is not None else _UNAVAILABLE
    if template.kind == "object":
        rendered: dict[str, Any] = {}
        for key, child in template.fields:
            value = _render(child, arguments, state_after, config, call_id)
            if value is _UNAVAILABLE:
                return _UNAVAILABLE
            rendered[key] = value
        return rendered
    if template.kind == "entity_state":
        if not template.path:
            return _UNAVAILABLE
        collection, argument_name, entity_path = template.path.split("|", 2)
        entity_id = arguments.get(argument_name)
        entities = state_after.get(collection)
        if not isinstance(entity_id, str) or not isinstance(entities, dict):
            return _UNAVAILABLE
        current: Any = entities.get(entity_id, _UNAVAILABLE)
        for part in entity_path.split("."):
            if not isinstance(current, dict) or part not in current:
                return _UNAVAILABLE
            current = current[part]
        return deepcopy(current)
    source = arguments if template.kind == "argument" else state_after
    nodes = _unambiguous_nodes(source, config.entity_collections if template.kind == "state_after" else ())
    return deepcopy(nodes.get(template.path, _UNAVAILABLE))


def _resolve_path(
    root: dict[str, Any],
    path: str,
    arguments: dict[str, Any],
    call_id: str | None,
) -> tuple[dict[str, Any], str] | None:
    parts = path.split(".")
    current: Any = root
    for index, part in enumerate(parts[:-1]):
        if not isinstance(current, dict):
            return None
        if part == "*":
            collection = parts[index - 1] if index else ""
            singular = {"people": "person"}.get(collection, collection[:-1] if collection.endswith("s") else collection)
            preferred = arguments.get(f"{singular}_id")
            candidates = {
                value
                for key, value in arguments.items()
                if key.endswith("_id") and isinstance(value, str) and value in current
            }
            if isinstance(preferred, str) and preferred in current:
                candidates.add(preferred)
            if len(candidates) == 1:
                current = current[next(iter(candidates))]
            elif len(current) == 1:
                current = next(iter(current.values()))
            else:
                return None
        elif part in current:
            current = current[part]
        else:
            return None
    if not isinstance(current, dict):
        return None
    key = parts[-1]
    if key == "*":
        candidates = {
            value
            for name, value in arguments.items()
            if name.endswith("_id") and isinstance(value, str) and value in current
        }
        if len(candidates) == 1:
            key = next(iter(candidates))
        elif call_id is not None and call_id not in current:
            key = call_id
        else:
            return None
    return current, key


def _apply_effects(
    state_before: dict[str, Any],
    arguments: dict[str, Any],
    effects: tuple[StateEffectTemplate, ...],
    config: InductionConfig,
    call_id: str | None,
) -> dict[str, Any] | None:
    state_after = deepcopy(state_before)
    for effect in effects:
        target = _resolve_path(state_after, effect.path, arguments, call_id)
        if target is None:
            return None
        parent, key = target
        if effect.operation == "delete":
            if key not in parent:
                return None
            del parent[key]
            continue
        if effect.value is None:
            return None
        value = _render(effect.value, arguments, state_after, config, call_id)
        if value is _UNAVAILABLE:
            return None
        parent[key] = value
    return state_after


class InducedWorldbook:
    def __init__(self, examples: list[InductionExample], config: InductionConfig | None = None) -> None:
        self.config = config or InductionConfig()
        self.rules = self._induce(examples)

    def _induce(self, examples: list[InductionExample]) -> tuple[InducedRule, ...]:
        by_tool: dict[str, list[InductionExample]] = {}
        for example in examples:
            by_tool.setdefault(example.tool_name, []).append(example)
        rules: list[InducedRule] = []
        for tool_name, tool_examples in sorted(by_tool.items()):
            feature_values: dict[str, set[str]] = {}
            feature_maps = {id(example): _feature_map(example, self.config) for example in tool_examples}
            signatures = {id(example): _outcome_signature(example, self.config) for example in tool_examples}
            effects_by_example = {id(example): _state_effects(example, self.config) for example in tool_examples}
            numeric_values: dict[str, set[float]] = {}
            for example in tool_examples:
                for path, value in feature_maps[id(example)].items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        numeric_values.setdefault(path, set()).add(float(value))
                    else:
                        encoded = _canonical(value)
                        feature_values.setdefault(path, set()).add(encoded)

            numeric_thresholds = {
                path: tuple(sorted(raw_values))
                for path, raw_values in numeric_values.items()
                if len(raw_values) > 1
            }

            eligible_paths = {
                path
                for path, values in feature_values.items()
                if len(values) <= self.config.max_categorical_values
                and len(values) / len(tool_examples) <= self.config.max_categorical_ratio
            }
            groups: dict[str, list[InductionExample]] = {}
            for example in tool_examples:
                groups.setdefault(signatures[id(example)], []).append(example)

            induction_groups: list[tuple[str, list[InductionExample]]] = []
            for signature, supporting in sorted(groups.items()):
                if len(supporting) < self.config.min_support:
                    continue
                regions = [supporting]
                for path in sorted(numeric_thresholds):
                    buckets: dict[float, list[InductionExample]] = {}
                    for example in tool_examples:
                        value = feature_maps[id(example)].get(path, _MISSING)
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            continue
                        buckets.setdefault(float(value), []).append(example)
                    runs: list[list[InductionExample]] = []
                    current: list[InductionExample] = []
                    for value in sorted(buckets):
                        bucket = buckets[value]
                        if all(signatures[id(example)] == signature for example in bucket):
                            current.extend(bucket)
                        elif current:
                            runs.append(current)
                            current = []
                    if current:
                        runs.append(current)
                    eligible_runs = [run for run in runs if len(run) >= self.config.min_support]
                    covered = {id(example) for run in eligible_runs for example in run}
                    if len(eligible_runs) > 1 and covered == {id(example) for example in supporting}:
                        regions = eligible_runs
                        break
                induction_groups.extend((signature, region) for region in regions)

            for signature, supporting in induction_groups:
                common_paths = set.intersection(*(set(feature_maps[id(example)]) for example in supporting)) if supporting else set()
                candidate_conditions: list[tuple[str, Any]] = []
                for path in sorted(common_paths & eligible_paths):
                    values = {feature_maps[id(example)][path] for example in supporting}
                    if len(values) == 1:
                        candidate_conditions.append((path, values.pop()))
                for path, thresholds in sorted(numeric_thresholds.items()):
                    support_values = [feature_maps[id(example)].get(path, _MISSING) for example in supporting]
                    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in support_values):
                        continue
                    for threshold in thresholds:
                        predicates = {float(value) <= threshold for value in support_values}
                        if len(predicates) == 1:
                            candidate_conditions.append(
                                (
                                    path,
                                    {"operator": "le", "value": threshold, "expected": predicates.pop()},
                                )
                            )

                conditions: list[tuple[str, Any]] = []
                remaining = list(tool_examples)
                while any(signatures[id(example)] != signature for example in remaining):
                    choices: list[tuple[int, str, Any, list[InductionExample]]] = []
                    for path, expected in candidate_conditions:
                        if any(
                            existing_path == path and _values_equal(existing_expected, expected)
                            for existing_path, existing_expected in conditions
                        ):
                            continue
                        filtered = [
                            example
                            for example in remaining
                            if _condition_matches(feature_maps[id(example)], path, expected)
                        ]
                        removed_conflicts = sum(signatures[id(example)] != signature for example in remaining) - sum(
                            signatures[id(example)] != signature for example in filtered
                        )
                        if removed_conflicts > 0:
                            choices.append((removed_conflicts, path, expected, filtered))
                    if not choices:
                        break
                    _, path, expected, remaining = sorted(choices, key=lambda item: (-item[0], item[1], _canonical(item[2])))[0]
                    conditions.append((path, expected))

                def matches(candidate: InductionExample) -> bool:
                    features = feature_maps[id(candidate)]
                    return all(_condition_matches(features, path, expected) for path, expected in conditions)

                matching = [example for example in tool_examples if matches(example)]
                conflicts = sum(signatures[id(example)] != signature for example in matching)
                confidence = len(supporting) / (len(supporting) + conflicts)
                response = _infer_value_template([example.data for example in supporting], supporting, self.config)
                if response is _UNAVAILABLE:
                    continue
                response_template = response
                messages = [str(example.error.get("message")) for example in supporting if example.error and example.error.get("message") is not None]
                error_message = messages[0] if messages and all(message == messages[0] for message in messages) else None
                effects = effects_by_example[id(supporting[0])]
                core = {
                    "tool_name": tool_name,
                    "conditions": conditions,
                    "ok": supporting[0].ok,
                    "error_code": _error_code(supporting[0].error),
                    "response_template": response_template.to_dict(),
                    "state_effects": [effect.to_dict() for effect in effects],
                }
                rules.append(
                    InducedRule(
                        rule_id=f"induced-{tool_name}-{_hash(core)[:12]}",
                        tool_name=tool_name,
                        conditions=tuple(conditions),
                        ok=supporting[0].ok,
                        error_code=_error_code(supporting[0].error),
                        error_message=error_message,
                        response_template=response_template,
                        state_effects=effects,
                        evidence_ids=tuple(sorted(example.evidence_id for example in supporting)),
                        support=len(supporting),
                        conflicts=conflicts,
                        confidence=round(confidence, 6),
                    )
                )
        return tuple(sorted(rules, key=lambda rule: rule.rule_id))

    def predict(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        state_before: dict[str, Any],
        call_id: str | None = None,
    ) -> InductionPrediction:
        query = InductionExample("query", tool_name, arguments, state_before, state_before, True, {}, call_id=call_id)
        features = _feature_map(query, self.config)
        matching = [
            rule
            for rule in self.rules
            if rule.tool_name == tool_name and all(_condition_matches(features, path, expected) for path, expected in rule.conditions)
        ]
        if not matching:
            return InductionPrediction.abstain("no_matching_rule")
        ranked = sorted(matching, key=lambda rule: (-rule.confidence, -rule.support, -len(rule.conditions), rule.rule_id))
        best = ranked[0]
        if best.confidence < self.config.min_confidence:
            return InductionPrediction.abstain("rule_confidence_below_threshold")
        if len(ranked) > 1:
            second = ranked[1]
            same_rank = (best.confidence, best.support, len(best.conditions)) == (second.confidence, second.support, len(second.conditions))
            if same_rank and (best.ok, best.error_code, best.state_effects) != (second.ok, second.error_code, second.state_effects):
                return InductionPrediction.abstain("ambiguous_matching_rules")

        state_after = _apply_effects(state_before, arguments, best.state_effects, self.config, call_id)
        if state_after is None:
            return InductionPrediction.abstain("state_effect_not_safely_applicable")
        rendered = _render(best.response_template, arguments, state_after, self.config, call_id)
        if rendered is _UNAVAILABLE or not isinstance(rendered, dict):
            return InductionPrediction.abstain("response_template_not_renderable")
        error = None
        if not best.ok:
            error = {"code": best.error_code or "reference_error"}
            if best.error_message:
                error["message"] = best.error_message
        return InductionPrediction(
            supported=True,
            ok=best.ok,
            data=rendered,
            error=error,
            state_after=state_after,
            confidence=best.confidence,
            evidence_ids=best.evidence_ids,
            rule_id=best.rule_id,
            support=best.support,
        )

    def report(self) -> dict[str, Any]:
        return {
            "rule_count": len(self.rules),
            "tools": sorted({rule.tool_name for rule in self.rules}),
            "rules": [rule.to_dict() for rule in self.rules],
        }
