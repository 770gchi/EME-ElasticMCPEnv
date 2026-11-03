"""Auditable worldbook patch proposals, validation, promotion, and rollback."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from hybrid_mcp_rl.traces.models import EpisodeTrace
from hybrid_mcp_rl.worldbook.builder import TraceExample, examples_from_traces
from hybrid_mcp_rl.worldbook.models import WorldbookRule

PROPOSAL_SCHEMA_VERSION = 1


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class ProposalValidation:
    passed: bool
    schema_errors: tuple[str, ...]
    invariant_errors: tuple[str, ...]
    historical_accuracy: float | None
    held_out_accuracy: float | None
    historical_examples: int
    held_out_examples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RulePatchProposal:
    proposal_id: str
    base_worldbook_hash: str
    operation: Literal["add", "update", "deprecate"]
    target_rule_id: str | None
    patch: dict[str, Any]
    classifications: tuple[str, ...]
    calibration_record_ids: tuple[str, ...]
    rationale: str
    status: Literal["pending", "approved", "rejected", "promoted"] = "pending"
    validation: ProposalValidation | None = None
    reviewer: str | None = None
    schema_version: int = PROPOSAL_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RulePatchProposal":
        value = dict(value)
        value["classifications"] = tuple(value["classifications"])
        value["calibration_record_ids"] = tuple(value["calibration_record_ids"])
        if value.get("validation"):
            validation = dict(value["validation"])
            validation["schema_errors"] = tuple(validation["schema_errors"])
            validation["invariant_errors"] = tuple(validation["invariant_errors"])
            value["validation"] = ProposalValidation(**validation)
        return cls(**value)


def _deep_merge(target: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(target)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def apply_proposal(document: dict[str, Any], proposal: RulePatchProposal) -> dict[str, Any]:
    updated = deepcopy(document)
    rules = updated.setdefault("rules", [])
    if proposal.operation == "add":
        rules.append(deepcopy(proposal.patch))
    else:
        index = next((index for index, rule in enumerate(rules) if rule.get("rule_id") == proposal.target_rule_id), None)
        if index is None:
            raise ValueError(f"Target rule does not exist: {proposal.target_rule_id}")
        if proposal.operation == "deprecate":
            rules.pop(index)
        else:
            rules[index] = _deep_merge(rules[index], proposal.patch)
    if isinstance(updated.get("version"), int):
        updated["version"] += 1
    return updated


def _target_rule_id(record: dict[str, Any]) -> str | None:
    provenance = (record.get("simulator_candidate") or {}).get("provenance", [])
    return next((item.removeprefix("worldbook:") for item in provenance if item.startswith("worldbook:")), None)


def _order_effect(record: dict[str, Any]) -> dict[str, Any]:
    transitions = record.get("sandbox_result", {}).get("transitions", [])
    order = next((item for item in transitions if item.get("entity_type") == "order"), None)
    if not order or not order.get("before") or not order.get("after"):
        return {}
    return {
        key: order["after"].get(key)
        for key in sorted(order["before"].keys() | order["after"].keys())
        if key != "version" and order["before"].get(key) != order["after"].get(key)
    }


def proposal_from_record(record: dict[str, Any], base_document: dict[str, Any]) -> RulePatchProposal | None:
    classifications = set(record.get("classifications", []))
    sandbox_result = record.get("sandbox_result", {})
    target_rule_id = _target_rule_id(record)
    operation: Literal["add", "update", "deprecate"]
    patch: dict[str, Any]
    rationale: str

    if "missing_rule" in classifications and sandbox_result.get("ok"):
        call = record["tool_call"]
        order_id = call.get("arguments", {}).get("order_id")
        order = sandbox_result.get("state_before", {}).get("orders", {}).get(order_id, {})
        effect = _order_effect(record)
        if not order or not effect:
            return None
        rule_core = {
            "tool": call["tool_name"],
            "preconditions": {
                "status": order.get("status"),
                "refunded": order.get("refunded"),
                "max_days_since_delivery": order.get("days_since_delivery"),
                "max_total": order.get("total"),
            },
            "state_effect": effect,
            "response_template": {key: value for key, value in sandbox_result.get("data", {}).items() if key == "status"},
            "evidence_ids": [f"calibration:{record['record_id']}"],
            "confidence": 1.0,
        }
        patch = {"rule_id": f"calibrated-{call['tool_name']}-{canonical_hash(rule_core)[:12]}", **rule_core}
        operation, target_rule_id = "add", None
        rationale = "Sandbox succeeded where no trusted simulator rule existed"
    elif target_rule_id and {"overbroad_rule", "wrong_precondition"} & classifications:
        error = sandbox_result.get("error") or {}
        if error.get("code") == "refund_window_expired":
            match = re.search(r"(\d+)\s+days", error.get("message", ""))
            if not match:
                return None
            patch = {"preconditions": {"max_days_since_delivery": int(match.group(1))}}
            rationale = "Tighten refund window to sandbox reference limit"
        else:
            return None
        operation = "update"
    elif target_rule_id and "wrong_state_effect" in classifications and sandbox_result.get("ok"):
        effect = _order_effect(record)
        if not effect:
            return None
        operation, patch = "update", {"state_effect": effect}
        rationale = "Align simulator state effect with sandbox transition"
    elif target_rule_id and "response_contract_mismatch" in classifications and sandbox_result.get("ok"):
        operation = "update"
        patch = {"response_template": sandbox_result.get("data", {})}
        rationale = "Align simulator response contract with sandbox"
    else:
        return None

    core = {"base": canonical_hash(base_document), "operation": operation, "target": target_rule_id, "patch": patch, "records": [record["record_id"]]}
    return RulePatchProposal(
        proposal_id="proposal-" + canonical_hash(core)[:20],
        base_worldbook_hash=canonical_hash(base_document),
        operation=operation,
        target_rule_id=target_rule_id,
        patch=patch,
        classifications=tuple(sorted(classifications)),
        calibration_record_ids=(record["record_id"],),
        rationale=rationale,
    )


def _predicts(rule: WorldbookRule, example: TraceExample) -> bool:
    if not rule.matches(example.order_state):
        return False
    if not example.ok:
        return False
    if rule.state_effect != example.state_effect:
        return False
    return all(example.response.get(key) == value for key, value in rule.response_template.items())


def _accuracy(document: dict[str, Any], traces: list[EpisodeTrace]) -> tuple[float | None, int]:
    examples = [example for example in examples_from_traces(traces) if example.transition_supported]
    if not examples:
        return None, 0
    rules = [WorldbookRule.from_dict(rule) for rule in document.get("rules", [])]
    correct = 0
    for example in examples:
        matching = [rule for rule in rules if rule.tool == example.tool and rule.matches(example.order_state)]
        if example.ok:
            correct += any(_predicts(rule, example) for rule in matching)
        else:
            correct += not matching
    return correct / len(examples), len(examples)


def validate_proposal(
    proposal: RulePatchProposal,
    base_document: dict[str, Any],
    historical_traces: list[EpisodeTrace],
    held_out_traces: list[EpisodeTrace],
    *,
    minimum_accuracy: float = 1.0,
    minimum_calibration_records: int = 1,
) -> RulePatchProposal:
    schema_errors: list[str] = []
    invariant_errors: list[str] = []
    if proposal.schema_version != PROPOSAL_SCHEMA_VERSION:
        schema_errors.append("unsupported proposal schema")
    if proposal.base_worldbook_hash != canonical_hash(base_document):
        schema_errors.append("proposal base hash does not match worldbook")
    if len(proposal.calibration_record_ids) < minimum_calibration_records:
        invariant_errors.append(
            f"calibration evidence count {len(proposal.calibration_record_ids)} below {minimum_calibration_records}"
        )
    try:
        updated = apply_proposal(base_document, proposal)
    except ValueError as exc:
        schema_errors.append(str(exc))
        updated = deepcopy(base_document)
    rule_ids: set[str] = set()
    for raw in updated.get("rules", []):
        required = {"rule_id", "tool", "preconditions", "state_effect", "response_template", "evidence_ids", "confidence"}
        missing = required - raw.keys()
        if missing:
            schema_errors.append(f"rule missing fields: {sorted(missing)}")
            continue
        if raw["rule_id"] in rule_ids:
            invariant_errors.append(f"duplicate rule_id: {raw['rule_id']}")
        rule_ids.add(raw["rule_id"])
        if not 0 <= float(raw["confidence"]) <= 1:
            invariant_errors.append(f"confidence outside 0..1: {raw['rule_id']}")
        if not raw["evidence_ids"]:
            invariant_errors.append(f"rule has no evidence: {raw['rule_id']}")
        invalid_effects = set(raw["state_effect"]) - {"status", "refunded"}
        if invalid_effects:
            invariant_errors.append(f"unsupported state effects for {raw['rule_id']}: {sorted(invalid_effects)}")
    historical_accuracy, historical_count = _accuracy(updated, historical_traces)
    held_out_accuracy, held_out_count = _accuracy(updated, held_out_traces)
    if historical_count and historical_accuracy is not None and historical_accuracy < minimum_accuracy:
        invariant_errors.append(f"historical accuracy {historical_accuracy:.3f} below {minimum_accuracy:.3f}")
    if held_out_count and held_out_accuracy is not None and held_out_accuracy < minimum_accuracy:
        invariant_errors.append(f"held-out accuracy {held_out_accuracy:.3f} below {minimum_accuracy:.3f}")
    if not historical_count:
        invariant_errors.append("no transition-supported historical replay cases")
    if not held_out_count:
        invariant_errors.append("no transition-supported held-out replay cases")
    validation = ProposalValidation(
        passed=not schema_errors and not invariant_errors,
        schema_errors=tuple(schema_errors),
        invariant_errors=tuple(invariant_errors),
        historical_accuracy=historical_accuracy,
        held_out_accuracy=held_out_accuracy,
        historical_examples=historical_count,
        held_out_examples=held_out_count,
    )
    return replace(proposal, validation=validation)


class WorldbookRegistry:
    """Filesystem registry with immutable versions and explicit human review."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.versions = self.root / "versions"
        self.proposals = self.root / "proposals"
        self.state_path = self.root / "state.json"

    def initialize(self, active_document: dict[str, Any]) -> str:
        self.versions.mkdir(parents=True, exist_ok=True)
        self.proposals.mkdir(parents=True, exist_ok=True)
        version_hash = self._write_version(active_document)
        if not self.state_path.exists():
            self._write_json(self.state_path, {"active": version_hash, "history": [version_hash]})
        return version_hash

    def _write_json(self, path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _write_version(self, document: dict[str, Any]) -> str:
        version_hash = canonical_hash(document)
        path = self.versions / f"{version_hash}.json"
        if not path.exists():
            self._write_json(path, document)
        return version_hash

    def state(self) -> dict[str, Any]:
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def active_document(self) -> dict[str, Any]:
        return json.loads((self.versions / f"{self.state()['active']}.json").read_text(encoding="utf-8"))

    def submit(self, proposal: RulePatchProposal) -> None:
        self.proposals.mkdir(parents=True, exist_ok=True)
        path = self.proposals / f"{proposal.proposal_id}.json"
        if path.exists():
            raise ValueError(f"Proposal already exists: {proposal.proposal_id}")
        self._write_json(path, proposal.to_dict())

    def load_proposal(self, proposal_id: str) -> RulePatchProposal:
        return RulePatchProposal.from_dict(json.loads((self.proposals / f"{proposal_id}.json").read_text(encoding="utf-8")))

    def save_proposal(self, proposal: RulePatchProposal) -> None:
        self._write_json(self.proposals / f"{proposal.proposal_id}.json", proposal.to_dict())

    def review(self, proposal_id: str, *, approve: bool, reviewer: str) -> RulePatchProposal:
        proposal = self.load_proposal(proposal_id)
        if proposal.status != "pending":
            raise ValueError(f"Proposal is not pending: {proposal.status}")
        if approve and (proposal.validation is None or not proposal.validation.passed):
            raise ValueError("Cannot approve a proposal that has not passed validation")
        reviewed = replace(proposal, status="approved" if approve else "rejected", reviewer=reviewer)
        self.save_proposal(reviewed)
        return reviewed

    def promote(self, proposal_id: str) -> str:
        proposal = self.load_proposal(proposal_id)
        if proposal.status != "approved":
            raise ValueError("Only approved proposals can be promoted")
        state = self.state()
        if proposal.base_worldbook_hash != state["active"]:
            raise ValueError("Proposal is stale: active worldbook has changed")
        updated = apply_proposal(self.active_document(), proposal)
        version_hash = self._write_version(updated)
        state["active"] = version_hash
        state["history"].append(version_hash)
        self._write_json(self.state_path, state)
        self.save_proposal(replace(proposal, status="promoted"))
        return version_hash

    def rollback(self, target_hash: str | None = None) -> str:
        state = self.state()
        if target_hash is None:
            if len(state["history"]) < 2:
                raise ValueError("No previous worldbook version to roll back to")
            target_hash = state["history"][-2]
        if not (self.versions / f"{target_hash}.json").exists():
            raise ValueError(f"Unknown worldbook version: {target_hash}")
        state["active"] = target_hash
        state["history"].append(target_hash)
        self._write_json(self.state_path, state)
        return target_hash

