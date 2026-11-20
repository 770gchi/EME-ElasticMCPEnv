"""Reference-query selection policies that never inspect reference labels."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class CalibrationCandidate:
    candidate_id: str
    tool_name: str
    arguments: dict[str, Any]
    state_before: dict[str, Any] | None
    simulator_supported: bool
    confidence: float
    support: int = 0
    mutating: bool = False
    risk_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.support < 0:
            raise ValueError("support cannot be negative")
        if not 0 <= self.risk_score <= 1:
            raise ValueError("risk_score must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class SelectionResult:
    strategy: str
    budget: int
    selected_ids: tuple[str, ...]
    scores: dict[str, float]
    reasons: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CalibrationSelectionStrategy(Protocol):
    name: str

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult: ...


def _validate(candidates: list[CalibrationCandidate], budget: int) -> int:
    if budget < 0:
        raise ValueError("budget cannot be negative")
    ids = [candidate.candidate_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate_id values must be unique")
    return min(budget, len(candidates))


def _result(name: str, budget: int, ranked: list[tuple[CalibrationCandidate, float, str]]) -> SelectionResult:
    selected = ranked[:budget]
    return SelectionResult(
        name,
        budget,
        tuple(candidate.candidate_id for candidate, _, _ in selected),
        {candidate.candidate_id: round(score, 6) for candidate, score, _ in selected},
        {candidate.candidate_id: reason for candidate, _, reason in selected},
    )


class RandomSelection:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult:
        budget = _validate(candidates, budget)
        ordered = sorted(candidates, key=lambda candidate: candidate.candidate_id)
        random.Random(self.seed).shuffle(ordered)
        return _result(self.name, budget, [(candidate, 0.0, f"seeded random selection (seed={self.seed})") for candidate in ordered])


class LowestConfidenceSelection:
    name = "lowest_confidence"

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult:
        budget = _validate(candidates, budget)
        ranked = sorted(candidates, key=lambda candidate: (candidate.confidence, candidate.simulator_supported, candidate.candidate_id))
        return _result(self.name, budget, [(candidate, 1 - candidate.confidence, "lowest simulator confidence") for candidate in ranked])


class LowestSupportSelection:
    name = "lowest_support"

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult:
        budget = _validate(candidates, budget)
        ranked = sorted(candidates, key=lambda candidate: (candidate.support, candidate.confidence, candidate.candidate_id))
        return _result(self.name, budget, [(candidate, 1 / (1 + candidate.support), "lowest supporting evidence count") for candidate in ranked])


class RiskFirstSelection:
    name = "risk_first"

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult:
        budget = _validate(candidates, budget)
        ranked = sorted(
            candidates,
            key=lambda candidate: (-candidate.risk_score, not candidate.mutating, candidate.confidence, candidate.candidate_id),
        )
        return _result(
            self.name,
            budget,
            [(candidate, candidate.risk_score, "highest declared mutation/risk score") for candidate in ranked],
        )


def _identity_path(path: tuple[str, ...]) -> bool:
    lowered = [part.lower() for part in path]
    return any(part in {"id", "ids"} or part.endswith("_id") or part.endswith("_ids") for part in lowered)


def _tokens(candidate: CalibrationCandidate) -> set[str]:
    tokens = {f"tool={candidate.tool_name}", f"mutating={candidate.mutating}"}

    def visit(value: Any, path: tuple[str, ...], source: str) -> None:
        normalized = path
        if source == "state" and len(path) >= 2 and path[0] in {"orders", "users", "products", "refunds", "coupon_ledger"}:
            normalized = (path[0], "*", *path[2:])
        path_text = ".".join(normalized)
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, (*path, str(key)), source)
            return
        tokens.add(f"{source}:path={path_text}")
        if not _identity_path(path) and isinstance(value, (str, bool)):
            tokens.add(f"{source}:{path_text}={json.dumps(value, sort_keys=True)}")

    visit(candidate.arguments, (), "arguments")
    visit(candidate.state_before or {}, (), "state")
    return tokens


def _token_distance(left_tokens: set[str], right_tokens: set[str]) -> float:
    union = left_tokens | right_tokens
    return 1 - len(left_tokens & right_tokens) / len(union) if union else 0.0


def _distance_matrix(candidates: list[CalibrationCandidate]) -> dict[tuple[str, str], float]:
    tokens = {candidate.candidate_id: _tokens(candidate) for candidate in candidates}
    distances: dict[tuple[str, str], float] = {}
    for left_index, left in enumerate(candidates):
        distances[(left.candidate_id, left.candidate_id)] = 0.0
        for right in candidates[left_index + 1 :]:
            distance = _token_distance(tokens[left.candidate_id], tokens[right.candidate_id])
            distances[(left.candidate_id, right.candidate_id)] = distance
            distances[(right.candidate_id, left.candidate_id)] = distance
    return distances


class DiversitySelection:
    name = "diversity"

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult:
        budget = _validate(candidates, budget)
        if not budget:
            return _result(self.name, 0, [])
        remaining = sorted(candidates, key=lambda candidate: candidate.candidate_id)
        distances = _distance_matrix(remaining)
        average_distances = {
            candidate.candidate_id: sum(distances[(candidate.candidate_id, other.candidate_id)] for other in remaining if other != candidate) / max(1, len(remaining) - 1)
            for candidate in remaining
        }
        first = sorted(remaining, key=lambda candidate: (-average_distances[candidate.candidate_id], candidate.candidate_id))[0]
        selected = [first]
        remaining.remove(first)
        scores = {first.candidate_id: average_distances[first.candidate_id]}
        while remaining and len(selected) < budget:
            novelty = {
                candidate.candidate_id: min(distances[(candidate.candidate_id, chosen.candidate_id)] for chosen in selected)
                for candidate in remaining
            }
            chosen = sorted(remaining, key=lambda candidate: (-novelty[candidate.candidate_id], candidate.candidate_id))[0]
            selected.append(chosen)
            remaining.remove(chosen)
            scores[chosen.candidate_id] = novelty[chosen.candidate_id]
        return _result(self.name, budget, [(candidate, scores[candidate.candidate_id], "greedy farthest-first coverage") for candidate in selected])


class UncertaintyDiversitySelection:
    name = "uncertainty_diversity"

    def __init__(self, *, uncertainty_weight: float = 0.45, diversity_weight: float = 0.25, scarcity_weight: float = 0.15, risk_weight: float = 0.15) -> None:
        weights = (uncertainty_weight, diversity_weight, scarcity_weight, risk_weight)
        if any(weight < 0 for weight in weights) or abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("selection weights must be non-negative and sum to 1")
        self.weights = weights

    def select(self, candidates: list[CalibrationCandidate], budget: int) -> SelectionResult:
        budget = _validate(candidates, budget)
        remaining = sorted(candidates, key=lambda candidate: candidate.candidate_id)
        distances = _distance_matrix(remaining)
        selected: list[CalibrationCandidate] = []
        chosen_scores: dict[str, float] = {}
        while remaining and len(selected) < budget:
            scored: list[tuple[float, CalibrationCandidate]] = []
            for candidate in remaining:
                uncertainty = 1 - candidate.confidence
                scarcity = 1 / (1 + candidate.support)
                if selected:
                    diversity = min(distances[(candidate.candidate_id, chosen.candidate_id)] for chosen in selected)
                else:
                    diversity = sum(
                        distances[(candidate.candidate_id, other.candidate_id)]
                        for other in remaining
                        if other != candidate
                    ) / max(1, len(remaining) - 1)
                risk = max(candidate.risk_score, float(candidate.mutating))
                score = sum(weight * component for weight, component in zip(self.weights, (uncertainty, diversity, scarcity, risk), strict=True))
                scored.append((score, candidate))
            score, chosen = sorted(scored, key=lambda item: (-item[0], item[1].candidate_id))[0]
            selected.append(chosen)
            remaining.remove(chosen)
            chosen_scores[chosen.candidate_id] = score
        return _result(
            self.name,
            budget,
            [(candidate, chosen_scores[candidate.candidate_id], "combined uncertainty, diversity, evidence scarcity, and declared risk") for candidate in selected],
        )


SELECTION_STRATEGIES: dict[str, CalibrationSelectionStrategy] = {
    strategy.name: strategy
    for strategy in (
        RandomSelection(),
        LowestConfidenceSelection(),
        LowestSupportSelection(),
        RiskFirstSelection(),
        DiversitySelection(),
        UncertaintyDiversitySelection(),
    )
}
