"""Extract replay-compatible entity transitions from canonical state snapshots."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.common.models import StateTransition

COLLECTION_ENTITY_TYPES = {
    "orders": "order",
    "users": "user",
    "refunds": "refund",
    "coupon_ledger": "coupon_ledger",
}


def validate_canonical_state(state: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for collection in COLLECTION_ENTITY_TYPES:
        if collection not in state:
            errors.append(f"missing state collection: {collection}")
        elif not isinstance(state[collection], dict):
            errors.append(f"state collection must be an object: {collection}")
    return errors


def extract_transitions(before: dict[str, Any], after: dict[str, Any]) -> list[StateTransition]:
    errors = [*validate_canonical_state(before), *validate_canonical_state(after)]
    if errors:
        raise ValueError("; ".join(errors))
    transitions: list[StateTransition] = []
    for collection, entity_type in COLLECTION_ENTITY_TYPES.items():
        before_entities = before[collection]
        after_entities = after[collection]
        for entity_id in sorted(before_entities.keys() | after_entities.keys()):
            old, new = before_entities.get(entity_id), after_entities.get(entity_id)
            if old == new:
                continue
            operation = "create" if old is None else "delete" if new is None else "update"
            transitions.append(StateTransition(entity_type, entity_id, operation, old, new))
    return transitions

