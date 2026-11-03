"""Capability compatibility checks for local or remote executor environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        return not self.errors


@dataclass(frozen=True, slots=True)
class CompatibilityPolicy:
    environment_schema_version: int = 1
    minimum_state_schema_version: int = 3
    maximum_state_schema_version: int = 3
    required_executors: tuple[str, ...] = ("program", "simulator", "sandbox")
    supported_executor_versions: tuple[str, ...] = ("1",)

    def check(self, capabilities: dict[str, Any]) -> CompatibilityReport:
        errors: list[str] = []
        warnings: list[str] = []
        environment_version = capabilities.get("environment_schema_version")
        state_version = capabilities.get("state_schema_version")
        if environment_version != self.environment_schema_version:
            errors.append(f"environment schema {environment_version!r} is incompatible with {self.environment_schema_version}")
        if not isinstance(state_version, int) or not self.minimum_state_schema_version <= state_version <= self.maximum_state_schema_version:
            errors.append(f"state schema {state_version!r} is outside supported range {self.minimum_state_schema_version}..{self.maximum_state_schema_version}")
        executors = capabilities.get("executors")
        if not isinstance(executors, dict):
            errors.append("executor capabilities are missing")
            executors = {}
        for required in self.required_executors:
            if required not in executors:
                errors.append(f"required executor is missing: {required}")
        for name, details in executors.items():
            version = details.get("version") if isinstance(details, dict) else None
            if version not in self.supported_executor_versions:
                errors.append(f"executor {name} version {version!r} is unsupported")
            if name not in self.required_executors:
                warnings.append(f"unknown optional executor: {name}")
        return CompatibilityReport(tuple(errors), tuple(warnings))

