"""Versioned calibration record contracts and execution-version lineage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CALIBRATION_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class CalibrationVersions:
    environment_schema: int
    state_schema: int
    router: str
    worldbook: str
    sandbox_adapter: str
    sandbox_adapter_version: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    record_id: str
    episode_id: str
    call_id: str
    tool_call: dict[str, Any]
    route_decision: dict[str, Any] | None
    versions: CalibrationVersions
    simulator_candidate: dict[str, Any] | None
    sandbox_result: dict[str, Any]
    differences: tuple[str, ...]
    classifications: tuple[str, ...]
    response_diff: dict[str, Any]
    transition_diff: dict[str, Any]
    is_mismatch: bool
    schema_version: int = CALIBRATION_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

