"""Leakage-safe, one-shot calibration-selection benchmark."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

from hybrid_mcp_rl.calibration.selection import CalibrationCandidate, CalibrationSelectionStrategy

from .models import ReconstructionCase
from .runner import ReconstructionBenchmarkRunner


def split_calibration_pool(
    cases: list[ReconstructionCase],
    *,
    pool_fraction: float = 0.25,
    seed: int = 20261104,
) -> tuple[list[ReconstructionCase], list[ReconstructionCase]]:
    """Split by episode, never by transition, using a stable hash."""

    if not 0 < pool_fraction < 1:
        raise ValueError("pool_fraction must be between 0 and 1")
    episodes = sorted({case.input.episode_id for case in cases})
    ranked = sorted(
        episodes,
        key=lambda episode_id: hashlib.sha256(f"{seed}:{episode_id}".encode()).hexdigest(),
    )
    pool_count = max(1, min(len(ranked) - 1, round(len(ranked) * pool_fraction)))
    pool_episodes = set(ranked[:pool_count])
    base = [case for case in cases if case.input.episode_id not in pool_episodes]
    pool = [case for case in cases if case.input.episode_id in pool_episodes]
    return base, pool


def candidates_from_pool(
    pool: list[ReconstructionCase],
    baseline: Any,
    *,
    mutating_tools: set[str],
) -> list[CalibrationCandidate]:
    """Create selector inputs without copying any Reference observation."""

    candidates: list[CalibrationCandidate] = []
    for case in pool:
        prediction = baseline.predict(case.input)
        mutating = case.input.tool_name in mutating_tools
        candidates.append(
            CalibrationCandidate(
                candidate_id=case.input.case_id,
                tool_name=case.input.tool_name,
                arguments=case.input.arguments,
                state_before=case.input.state_before,
                simulator_supported=prediction.supported,
                confidence=prediction.confidence if prediction.supported else 0.0,
                support=int(prediction.metadata.get("support", 0)),
                mutating=mutating,
                risk_score=1.0 if mutating else 0.0,
                metadata={"episode_id": case.input.episode_id},
            )
        )
    return candidates


class CalibrationSelectionBenchmark:
    """Measure how selected pool labels improve a frozen evaluation set.

    Every strategy sees candidates derived from the same initial model. Reference
    labels are joined back only after `select` returns. This is one-shot active
    selection, not an adaptive multi-round algorithm.
    """

    def __init__(self, baseline_factory: Callable[[list[ReconstructionCase]], Any]) -> None:
        self.baseline_factory = baseline_factory
        self.runner = ReconstructionBenchmarkRunner()

    def run(
        self,
        base_cases: list[ReconstructionCase],
        pool_cases: list[ReconstructionCase],
        evaluation_cases: list[ReconstructionCase],
        *,
        strategies: list[CalibrationSelectionStrategy],
        budgets: tuple[int, ...],
        mutating_tools: set[str],
    ) -> dict[str, Any]:
        if any(budget < 0 for budget in budgets):
            raise ValueError("budgets cannot be negative")
        initial = self.baseline_factory(base_cases)
        candidates = candidates_from_pool(pool_cases, initial, mutating_tools=mutating_tools)
        labels_by_id = {case.input.case_id: case for case in pool_cases}
        strategy_reports: dict[str, list[dict[str, Any]]] = {}
        evaluation_cache: dict[frozenset[str], dict[str, Any]] = {}
        for strategy in strategies:
            points: list[dict[str, Any]] = []
            unique_budgets = sorted(set(budgets))
            maximum_budget = max(unique_budgets, default=0)
            full_selection = strategy.select(candidates, maximum_budget)
            for budget in sorted(set(budgets)):
                selected_ids = full_selection.selected_ids[: min(budget, len(full_selection.selected_ids))]
                selection_key = frozenset(selected_ids)
                if selection_key not in evaluation_cache:
                    revealed = [labels_by_id[candidate_id] for candidate_id in selected_ids]
                    calibrated = self.baseline_factory([*base_cases, *revealed])
                    evaluation_cache[selection_key] = self.runner.run(calibrated, evaluation_cases)["summary"]
                points.append(
                    {
                        "budget": budget,
                        "selected": list(selected_ids),
                        "selection_scores": {candidate_id: full_selection.scores[candidate_id] for candidate_id in selected_ids},
                        "selection_reasons": {candidate_id: full_selection.reasons[candidate_id] for candidate_id in selected_ids},
                        "summary": evaluation_cache[selection_key],
                    }
                )
            strategy_reports[strategy.name] = points
        return {
            "protocol": "one_shot_reference_selection_v1",
            "base_cases": len(base_cases),
            "pool_cases": len(pool_cases),
            "evaluation_cases": len(evaluation_cases),
            "budgets": sorted(set(budgets)),
            "strategies": strategy_reports,
        }
