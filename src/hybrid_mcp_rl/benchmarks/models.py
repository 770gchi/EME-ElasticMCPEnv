"""Contracts that keep reconstruction inputs separate from reference labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hybrid_mcp_rl.traces.models import Observation


@dataclass(frozen=True, slots=True)
class ReconstructionInput:
    case_id: str
    episode_id: str
    call_id: str
    tool_name: str
    arguments: dict[str, Any]
    state_before: dict[str, Any] | None
    history: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ReconstructionCase:
    input: ReconstructionInput
    reference: Observation
    evidence_id: str | None = None


@dataclass(frozen=True, slots=True)
class ReconstructionPrediction:
    supported: bool
    observation: Observation | None = None
    confidence: float = 0.0
    provenance: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def abstain(cls, reason: str) -> "ReconstructionPrediction":
        return cls(False, metadata={"reason": reason})
