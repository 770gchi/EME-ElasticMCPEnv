"""Paired, trajectory-clustered statistics for reconstruction reports."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


DEFAULT_PAIRED_METRICS = ("supported", "ok", "error_code", "data_exact", "state_delta_exact")


def _quantile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a quantile of no values")
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def paired_cluster_bootstrap(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    *,
    metrics: tuple[str, ...] = DEFAULT_PAIRED_METRICS,
    samples: int = 10_000,
    seed: int = 20261104,
) -> dict[str, Any]:
    """Compare the same cases while resampling whole episodes with replacement."""

    if samples < 100:
        raise ValueError("samples must be at least 100")
    raw_a, raw_b = report_a.get("cases", []), report_b.get("cases", [])
    cases_a = {case["case_id"]: case for case in raw_a}
    cases_b = {case["case_id"]: case for case in raw_b}
    if len(cases_a) != len(raw_a) or len(cases_b) != len(raw_b):
        raise ValueError("paired reports cannot contain duplicate case ids")
    if not cases_a or set(cases_a) != set(cases_b):
        raise ValueError("paired reports must contain the same non-empty case ids")
    for case_id in cases_a:
        if cases_a[case_id].get("episode_id") != cases_b[case_id].get("episode_id"):
            raise ValueError(f"episode mismatch for case {case_id}")

    result: dict[str, Any] = {
        "baseline_a": report_a.get("baseline"),
        "baseline_b": report_b.get("baseline"),
        "cases": len(cases_a),
        "episodes": len({case["episode_id"] for case in cases_a.values()}),
        "bootstrap_samples": samples,
        "seed": seed,
        "metrics": {},
    }
    for metric_index, metric in enumerate(metrics):
        clusters: dict[str, list[int]] = defaultdict(list)
        wins = ties = losses = 0
        for case_id in sorted(cases_a):
            a_checks, b_checks = cases_a[case_id]["checks"], cases_b[case_id]["checks"]
            if metric not in a_checks or metric not in b_checks:
                raise ValueError(f"missing paired metric: {metric}")
            difference = int(bool(a_checks[metric])) - int(bool(b_checks[metric]))
            clusters[cases_a[case_id]["episode_id"]].append(difference)
            wins += difference > 0
            ties += difference == 0
            losses += difference < 0

        episode_ids = sorted(clusters)
        observed = sum(sum(values) for values in clusters.values()) / sum(len(values) for values in clusters.values())
        rng = random.Random(seed + metric_index)
        bootstrap_values = []
        for _ in range(samples):
            sampled = [rng.choice(episode_ids) for _ in episode_ids]
            numerator = sum(sum(clusters[episode_id]) for episode_id in sampled)
            denominator = sum(len(clusters[episode_id]) for episode_id in sampled)
            bootstrap_values.append(numerator / denominator)
        bootstrap_values.sort()
        result["metrics"][metric] = {
            "mean_difference": observed,
            "ci95": [_quantile(bootstrap_values, 0.025), _quantile(bootstrap_values, 0.975)],
            "wins": wins,
            "ties": ties,
            "losses": losses,
        }
    return result
