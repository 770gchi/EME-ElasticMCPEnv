"""Versioned benchmark suite, case, and step contracts."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

BENCHMARK_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class BenchmarkStep:
    tool_name: str
    arguments: dict[str, Any]
    expected_executor: Literal["program", "simulator", "sandbox"]
    expected_ok: bool
    expected_error_code: str | None = None
    expected_data: dict[str, Any] = field(default_factory=dict)
    expected_state_version_after: int | None = None
    sandbox_required: bool = False
    unchanged_paths: tuple[str, ...] = ()
    call_id: str | None = None
    expected_state_version: int | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BenchmarkStep":
        value = dict(value)
        value["unchanged_paths"] = tuple(value.get("unchanged_paths", []))
        return cls(**value)


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    case_id: str
    category: str
    description: str
    steps: tuple[BenchmarkStep, ...]
    final_state: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BenchmarkCase":
        return cls(
            case_id=value["case_id"],
            category=value["category"],
            description=value["description"],
            steps=tuple(BenchmarkStep.from_dict(step) for step in value["steps"]),
            final_state=value.get("final_state", {}),
            tags=tuple(value.get("tags", [])),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkSuite:
    suite_id: str
    domain: str
    cases: tuple[BenchmarkCase, ...]
    schema_version: int = BENCHMARK_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "BenchmarkSuite":
        return cls(
            suite_id=value["suite_id"],
            domain=value["domain"],
            cases=tuple(BenchmarkCase.from_dict(case) for case in value["cases"]),
            schema_version=value.get("schema_version", BENCHMARK_SCHEMA_VERSION),
        )


def load_suite(path: str | Path) -> BenchmarkSuite:
    return BenchmarkSuite.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def validate_suite(suite: BenchmarkSuite) -> list[str]:
    errors: list[str] = []
    if suite.schema_version != BENCHMARK_SCHEMA_VERSION:
        errors.append(f"unsupported benchmark schema: {suite.schema_version}")
    seen: set[str] = set()
    for case in suite.cases:
        if case.case_id in seen:
            errors.append(f"duplicate case_id: {case.case_id}")
        seen.add(case.case_id)
        if not case.steps:
            errors.append(f"case has no steps: {case.case_id}")
        for index, step in enumerate(case.steps):
            if step.expected_executor not in {"program", "simulator", "sandbox"}:
                errors.append(f"invalid executor in {case.case_id}[{index}]")
            if step.expected_ok and step.expected_error_code:
                errors.append(f"successful step cannot expect an error in {case.case_id}[{index}]")
    return errors

