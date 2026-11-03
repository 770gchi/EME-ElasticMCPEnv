"""Rule model and conservative precondition evaluation for worldbooks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class WorldbookRule:
    rule_id: str
    tool: str
    preconditions: dict[str, Any]
    state_effect: dict[str, Any]
    response_template: dict[str, Any]
    evidence_ids: tuple[str, ...]
    confidence: float

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "WorldbookRule":
        return cls(
            rule_id=value["rule_id"],
            tool=value["tool"],
            preconditions=value.get("preconditions", {}),
            state_effect=value.get("state_effect", {}),
            response_template=value.get("response_template", {}),
            evidence_ids=tuple(value.get("evidence_ids", [])),
            confidence=float(value["confidence"]),
        )

    def matches(self, order: dict[str, Any]) -> bool:
        for key, expected in self.preconditions.items():
            actual = order.get(key)
            if key.startswith("max_"):
                actual = order.get(key.removeprefix("max_"))
                if actual is None or actual > expected:
                    return False
            elif key.startswith("min_"):
                actual = order.get(key.removeprefix("min_"))
                if actual is None or actual < expected:
                    return False
            elif isinstance(expected, list):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

