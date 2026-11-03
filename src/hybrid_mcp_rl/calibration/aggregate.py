"""Aggregate calibration records into actionable discrepancy slices."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable


def aggregate_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    materialized = list(records)
    classifications = Counter(classification for record in materialized for classification in record.get("classifications", []))
    tools = Counter(record.get("tool_call", {}).get("tool_name", "unknown") for record in materialized)
    worldbooks = Counter(record.get("versions", {}).get("worldbook", "unknown") for record in materialized)
    adapters = Counter(
        f"{record.get('versions', {}).get('sandbox_adapter', 'unknown')}@{record.get('versions', {}).get('sandbox_adapter_version', 'unknown')}"
        for record in materialized
    )
    return {
        "total_records": len(materialized),
        "mismatch_records": sum(bool(record.get("is_mismatch")) for record in materialized),
        "classification_counts": dict(sorted(classifications.items())),
        "tool_counts": dict(sorted(tools.items())),
        "worldbook_counts": dict(sorted(worldbooks.items())),
        "sandbox_adapter_counts": dict(sorted(adapters.items())),
    }

