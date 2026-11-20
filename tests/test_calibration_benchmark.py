from copy import deepcopy

from hybrid_mcp_rl.benchmarks import CalibrationSelectionBenchmark, DeterministicWorldbookBaseline, split_calibration_pool
from hybrid_mcp_rl.benchmarks.models import ReconstructionCase, ReconstructionInput
from hybrid_mcp_rl.calibration.selection import LowestConfidenceSelection
from hybrid_mcp_rl.traces import Observation


def case(case_id: str, episode_id: str, order_id: str) -> ReconstructionCase:
    before = {"orders": {order_id: {"order_id": order_id, "status": "pending", "address": "old"}}}
    after = deepcopy(before)
    return ReconstructionCase(
        ReconstructionInput(case_id, episode_id, case_id, "get_order", {"order_id": order_id}, before),
        Observation(case_id, True, before["orders"][order_id], None, before, after),
        case_id,
    )


def test_episode_grouped_split_is_deterministic_and_disjoint():
    cases = [case(f"c{i}-{j}", f"ep-{i}", f"o{i}-{j}") for i in range(8) for j in range(2)]

    first = split_calibration_pool(cases, pool_fraction=0.25, seed=7)
    second = split_calibration_pool(cases, pool_fraction=0.25, seed=7)
    base, pool = first

    assert first == second
    assert {item.input.episode_id for item in base}.isdisjoint({item.input.episode_id for item in pool})
    assert len(base) + len(pool) == len(cases)


def test_revealed_pool_label_can_improve_worldbook_without_test_label_access():
    base = [case("base", "base-ep", "o1")]
    pool = [case("pool", "pool-ep", "o2")]
    evaluation = [case("test", "test-ep", "o3")]
    benchmark = CalibrationSelectionBenchmark(DeterministicWorldbookBaseline)

    report = benchmark.run(
        base,
        pool,
        evaluation,
        strategies=[LowestConfidenceSelection()],
        budgets=(0, 1),
        mutating_tools=set(),
    )
    zero, one = report["strategies"]["lowest_confidence"]

    assert zero["summary"]["coverage"] == 0.0
    assert one["summary"]["coverage"] == 1.0
    assert one["selected"] == ["pool"]


def test_strategy_is_ranked_once_and_budget_points_use_nested_prefixes():
    class CountingStrategy:
        name = "counting"

        def __init__(self):
            self.calls = 0

        def select(self, candidates, budget):
            from hybrid_mcp_rl.calibration.selection import LowestConfidenceSelection

            self.calls += 1
            return LowestConfidenceSelection().select(candidates, budget)

    base = [case("base", "base-ep", "o1")]
    pool = [case(f"pool-{i}", f"pool-ep-{i}", f"o{i + 2}") for i in range(3)]
    evaluation = [case("test", "test-ep", "o9")]
    strategy = CountingStrategy()

    report = CalibrationSelectionBenchmark(DeterministicWorldbookBaseline).run(
        base,
        pool,
        evaluation,
        strategies=[strategy],
        budgets=(0, 1, 2),
        mutating_tools=set(),
    )
    points = report["strategies"]["counting"]

    assert strategy.calls == 1
    assert points[0]["selected"] == []
    assert points[1]["selected"] == points[2]["selected"][:1]
