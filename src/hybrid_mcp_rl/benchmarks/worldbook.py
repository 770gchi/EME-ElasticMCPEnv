"""Adapter from reconstruction cases to the deterministic induced worldbook."""

from __future__ import annotations

from hybrid_mcp_rl.traces.models import Observation
from hybrid_mcp_rl.worldbook.induction import InducedWorldbook, InductionConfig, InductionExample

from .models import ReconstructionCase, ReconstructionInput, ReconstructionPrediction


class DeterministicWorldbookBaseline:
    name = "deterministic_worldbook"

    def __init__(
        self,
        build_cases: list[ReconstructionCase],
        *,
        config: InductionConfig | None = None,
        name: str = "deterministic_worldbook",
    ) -> None:
        if not name:
            raise ValueError("worldbook baseline name is required")
        self.name = name
        examples = [
            InductionExample(
                case.evidence_id or case.input.case_id,
                case.input.tool_name,
                case.input.arguments,
                case.reference.state_before or {},
                case.reference.state_after or case.reference.state_before or {},
                case.reference.ok,
                case.reference.data,
                case.reference.error,
                case.input.call_id,
            )
            for case in build_cases
            if case.reference.state_before is not None and case.reference.state_after is not None
        ]
        self.worldbook = InducedWorldbook(examples, config)

    def predict(self, query: ReconstructionInput) -> ReconstructionPrediction:
        if query.state_before is None:
            return ReconstructionPrediction.abstain("missing_state_before")
        result = self.worldbook.predict(query.tool_name, query.arguments, query.state_before, query.call_id)
        if not result.supported:
            return ReconstructionPrediction.abstain(result.reason or "worldbook_abstained")
        return ReconstructionPrediction(
            True,
            Observation(
                query.call_id,
                result.ok,
                result.data or {},
                result.error,
                query.state_before,
                result.state_after,
                {"predicted_by": self.name, "rule_id": result.rule_id},
            ),
            result.confidence,
            result.evidence_ids,
            {"rule_id": result.rule_id, "support": result.support},
        )

    def report(self) -> dict[str, object]:
        return self.worldbook.report()
