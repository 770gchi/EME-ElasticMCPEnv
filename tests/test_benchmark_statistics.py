import pytest

from hybrid_mcp_rl.benchmarks import paired_cluster_bootstrap


def report(name, values):
    return {
        "baseline": name,
        "cases": [
            {
                "case_id": case_id,
                "episode_id": episode_id,
                "checks": {metric: value for metric in ("supported", "ok", "error_code", "data_exact", "state_delta_exact")},
            }
            for case_id, episode_id, value in values
        ],
    }


def test_paired_bootstrap_resamples_episodes_and_reports_case_wins():
    a = report("a", [("a1", "episode-a", True), ("a2", "episode-a", True), ("b1", "episode-b", False)])
    b = report("b", [("a1", "episode-a", False), ("a2", "episode-a", False), ("b1", "episode-b", True)])

    comparison = paired_cluster_bootstrap(a, b, samples=1000, seed=7)
    metric = comparison["metrics"]["ok"]

    assert comparison["episodes"] == 2 and comparison["cases"] == 3
    assert metric["mean_difference"] == pytest.approx(1 / 3)
    assert (metric["wins"], metric["ties"], metric["losses"]) == (2, 0, 1)
    assert metric["ci95"][0] <= metric["mean_difference"] <= metric["ci95"][1]
    assert paired_cluster_bootstrap(a, b, samples=1000, seed=7) == comparison


def test_paired_bootstrap_rejects_unpaired_or_misclustered_reports():
    a = report("a", [("case", "episode-a", True)])
    missing = report("b", [("other", "episode-a", True)])
    moved = report("b", [("case", "episode-b", True)])

    with pytest.raises(ValueError, match="same non-empty"):
        paired_cluster_bootstrap(a, missing)
    with pytest.raises(ValueError, match="episode mismatch"):
        paired_cluster_bootstrap(a, moved)

    duplicate = report("b", [("case", "episode-a", True), ("case", "episode-a", False)])
    with pytest.raises(ValueError, match="duplicate"):
        paired_cluster_bootstrap(duplicate, duplicate)
