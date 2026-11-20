"""Dependency-free, auditable baselines for environment reconstruction."""

from __future__ import annotations

import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from hybrid_mcp_rl.traces.models import Observation

from .dataset import input_fingerprint
from .models import ReconstructionCase, ReconstructionInput, ReconstructionPrediction


def _input_key(query: ReconstructionInput) -> str:
    return input_fingerprint(query)


def _outcome_key(observation: Observation) -> str:
    return json.dumps(
        {"ok": observation.ok, "data": observation.data, "error": observation.error, "state_after": observation.state_after},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _copy_observation(source: Observation, query: ReconstructionInput, baseline: str) -> Observation:
    return Observation(
        call_id=query.call_id,
        ok=source.ok,
        data=deepcopy(source.data),
        error=deepcopy(source.error),
        state_before=deepcopy(query.state_before),
        state_after=deepcopy(source.state_after),
        metadata={**deepcopy(source.metadata), "predicted_by": baseline},
    )


class ExactReplayBaseline:
    """Replay only an identical tool/arguments/pre-state example."""

    name = "exact_replay"

    def __init__(self, build_cases: list[ReconstructionCase]) -> None:
        grouped: dict[str, list[ReconstructionCase]] = defaultdict(list)
        for case in build_cases:
            grouped[_input_key(case.input)].append(case)
        self._index = grouped

    def predict(self, query: ReconstructionInput) -> ReconstructionPrediction:
        matches = self._index.get(_input_key(query), [])
        if not matches:
            return ReconstructionPrediction.abstain("unseen_exact_input")
        outcomes = {_outcome_key(case.reference) for case in matches}
        if len(outcomes) != 1:
            return ReconstructionPrediction.abstain("conflicting_exact_outcomes")
        source = matches[0]
        return ReconstructionPrediction(
            True,
            _copy_observation(source.reference, query, self.name),
            confidence=1.0,
            provenance=tuple(sorted({case.evidence_id or case.input.case_id for case in matches})),
        )


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    flattened: dict[str, Any] = {}
    for key in sorted(value):
        path = f"{prefix}.{key}" if prefix else str(key)
        child = value[key]
        if isinstance(child, dict):
            flattened.update(_flatten(child, path))
        else:
            flattened[path] = child
    return flattened


def _mapping_similarity(left: dict[str, Any] | None, right: dict[str, Any] | None) -> float:
    left_flat, right_flat = _flatten(left or {}), _flatten(right or {})
    keys = set(left_flat) | set(right_flat)
    if not keys:
        return 1.0
    return sum(key in left_flat and key in right_flat and left_flat[key] == right_flat[key] for key in keys) / len(keys)


@dataclass(frozen=True, slots=True)
class _Neighbor:
    score: float
    case: ReconstructionCase


class RetrievalBaseline:
    """Nearest trace baseline using explicit field overlap, without embeddings."""

    name = "trace_retrieval"

    def __init__(self, build_cases: list[ReconstructionCase], *, min_score: float = 0.35) -> None:
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        self._build_cases = tuple(build_cases)
        self.min_score = min_score

    def _score(self, query: ReconstructionInput, candidate: ReconstructionCase) -> float:
        if query.tool_name != candidate.input.tool_name:
            return 0.0
        argument_score = _mapping_similarity(query.arguments, candidate.input.arguments)
        state_score = _mapping_similarity(query.state_before, candidate.input.state_before)
        return 0.6 * argument_score + 0.4 * state_score

    def predict(self, query: ReconstructionInput) -> ReconstructionPrediction:
        neighbors = self.neighbors(query)
        if not neighbors:
            return ReconstructionPrediction.abstain("unseen_tool")
        best = neighbors[0]
        if best.score < self.min_score:
            return ReconstructionPrediction.abstain("below_similarity_threshold")
        return ReconstructionPrediction(
            True,
            _copy_observation(best.case.reference, query, self.name),
            confidence=round(best.score, 6),
            provenance=(best.case.evidence_id or best.case.input.case_id,),
            metadata={"neighbor_case_id": best.case.input.case_id},
        )

    def neighbors(self, query: ReconstructionInput, limit: int | None = None) -> list[_Neighbor]:
        if limit is not None and limit < 0:
            raise ValueError("limit cannot be negative")
        ranked = sorted(
            (_Neighbor(self._score(query, case), case) for case in self._build_cases if case.input.tool_name == query.tool_name),
            key=lambda item: (-item.score, item.case.input.case_id),
        )
        return ranked if limit is None else ranked[:limit]
