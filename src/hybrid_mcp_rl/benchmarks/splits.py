"""Leakage-safe deterministic episode splits for reconstruction experiments."""

from __future__ import annotations

import hashlib
from collections import Counter

from hybrid_mcp_rl.traces.models import EpisodeTrace


SPLIT_ALGORITHM = "episode_tool_coverage_v1"


def _tools(trace: EpisodeTrace) -> set[str]:
    return {
        str(event.content["tool_name"])
        for event in trace.events
        if event.kind == "action" and isinstance(event.content.get("tool_name"), str)
    }


def _rank(seed: int, episode_id: str) -> str:
    return hashlib.sha256(f"{seed}:{episode_id}".encode()).hexdigest()


def split_episode_traces(
    traces: list[EpisodeTrace],
    *,
    validation_fraction: float = 0.25,
    seed: int = 20261104,
) -> tuple[list[EpisodeTrace], list[EpisodeTrace]]:
    """Split whole episodes while preserving construction support for tools.

    The assignment examines action tool names only. Observation contents and
    reference outcomes are never used to choose the validation episodes.
    """

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(traces) < 2:
        raise ValueError("at least two episodes are required")
    ids = [trace.episode_id for trace in traces]
    if len(ids) != len(set(ids)):
        raise ValueError("episode ids must be unique")

    target = max(1, min(len(traces) - 1, round(len(traces) * validation_fraction)))
    trace_tools = {trace.episode_id: _tools(trace) for trace in traces}
    tool_episode_counts = Counter(tool for tools in trace_tools.values() for tool in tools)
    eligible_tools = {tool for tool, count in tool_episode_counts.items() if count >= 2}
    selected: set[str] = set()
    selected_tool_counts: Counter[str] = Counter()

    while len(selected) < target:
        candidates = []
        for trace in traces:
            episode_id = trace.episode_id
            if episode_id in selected:
                continue
            tools = trace_tools[episode_id]
            preserves_construction = all(selected_tool_counts[tool] + 1 < tool_episode_counts[tool] for tool in tools)
            uncovered = len((tools & eligible_tools) - set(selected_tool_counts))
            candidates.append((preserves_construction, uncovered, _rank(seed, episode_id), episode_id))
        preserving = [candidate for candidate in candidates if candidate[0]]
        pool = preserving or candidates
        if not pool:
            raise AssertionError("no split candidate available")
        _, _, _, chosen = min(pool, key=lambda item: (-int(item[0]), -item[1], item[2], item[3]))
        selected.add(chosen)
        selected_tool_counts.update(trace_tools[chosen])

    construction = sorted((trace for trace in traces if trace.episode_id not in selected), key=lambda item: item.episode_id)
    validation = sorted((trace for trace in traces if trace.episode_id in selected), key=lambda item: item.episode_id)
    return construction, validation
