import pytest

from hybrid_mcp_rl.calibration.selection import (
    CalibrationCandidate,
    DiversitySelection,
    LowestConfidenceSelection,
    LowestSupportSelection,
    RandomSelection,
    RiskFirstSelection,
    UncertaintyDiversitySelection,
)


def candidate(index, *, confidence, support, tool="read", mutating=False, status="pending"):
    return CalibrationCandidate(
        f"c{index}",
        tool,
        {"order_id": f"o{index}"},
        {"orders": {f"o{index}": {"status": status}}},
        confidence > 0,
        confidence,
        support,
        mutating,
        1.0 if mutating else 0.0,
    )


CASES = [
    candidate(1, confidence=0.9, support=10),
    candidate(2, confidence=0.1, support=1, tool="refund", mutating=True, status="delivered"),
    candidate(3, confidence=0.0, support=0, tool="exchange", mutating=True, status="delivered"),
    candidate(4, confidence=0.4, support=2, tool="lookup", status="missing"),
]


def test_simple_selection_strategies_are_budgeted_and_deterministic():
    assert RandomSelection(seed=7).select(CASES, 2) == RandomSelection(seed=7).select(CASES, 2)
    assert LowestConfidenceSelection().select(CASES, 2).selected_ids == ("c3", "c2")
    assert LowestSupportSelection().select(CASES, 2).selected_ids == ("c3", "c2")
    assert RiskFirstSelection().select(CASES, 2).selected_ids == ("c3", "c2")


def test_diversity_and_combined_selection_return_unique_candidates_without_labels():
    diversity = DiversitySelection().select(CASES, 3)
    combined = UncertaintyDiversitySelection().select(CASES, 3)

    assert len(set(diversity.selected_ids)) == 3
    assert len(set(combined.selected_ids)) == 3
    assert "c3" in combined.selected_ids
    assert all(candidate_id in combined.reasons for candidate_id in combined.selected_ids)
    assert not any(hasattr(item, "reference") for item in CASES)


def test_selection_validates_budget_ids_and_weights():
    with pytest.raises(ValueError, match="budget"):
        LowestConfidenceSelection().select(CASES, -1)
    with pytest.raises(ValueError, match="unique"):
        DiversitySelection().select([CASES[0], CASES[0]], 1)
    with pytest.raises(ValueError, match="sum to 1"):
        UncertaintyDiversitySelection(uncertainty_weight=1.0)


def test_diversity_scales_to_realistic_pool_without_retokenizing_pairs(monkeypatch):
    import hybrid_mcp_rl.calibration.selection as selection

    candidates = [candidate(index, confidence=0.5, support=1, tool=f"tool-{index % 5}", status=f"s-{index % 3}") for index in range(100)]
    calls = 0
    original = selection._tokens

    def counted(item):
        nonlocal calls
        calls += 1
        return original(item)

    monkeypatch.setattr(selection, "_tokens", counted)
    result = DiversitySelection().select(candidates, 25)

    assert len(result.selected_ids) == 25
    assert calls == len(candidates)
