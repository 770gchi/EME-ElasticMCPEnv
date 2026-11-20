"""Deterministic scoring for hidden-label environment reconstruction."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

from .models import ReconstructionCase, ReconstructionInput, ReconstructionPrediction


class ReconstructionBaseline(Protocol):
    name: str

    def predict(self, query: ReconstructionInput) -> ReconstructionPrediction: ...


_MISSING = object()


def _leaf_changes(before: Any, after: Any, prefix: str = "") -> set[str]:
    if isinstance(before, dict) and isinstance(after, dict):
        changes: set[str] = set()
        for key in sorted(set(before) | set(after)):
            path = f"{prefix}.{key}" if prefix else str(key)
            changes |= _leaf_changes(before.get(key, _MISSING), after.get(key, _MISSING), path)
        return changes
    if before == after:
        return set()
    old = "<missing>" if before is _MISSING else json.dumps(before, sort_keys=True, ensure_ascii=False)
    new = "<missing>" if after is _MISSING else json.dumps(after, sort_keys=True, ensure_ascii=False)
    return {f"{prefix}:{old}->{new}"}


def _error_code(error: dict[str, Any] | None) -> str | None:
    return str(error.get("code")) if error and error.get("code") is not None else None


@dataclass(slots=True)
class _Counts:
    supported: int = 0
    ok_correct: int = 0
    error_correct: int = 0
    data_correct: int = 0
    no_op_correct: int = 0
    state_eligible: int = 0
    state_tp: int = 0
    state_fp: int = 0
    state_fn: int = 0
    state_delta_exact: int = 0
    expected_failures: int = 0
    false_successes: int = 0
    expected_successes: int = 0
    false_failures: int = 0
    expected_no_ops: int = 0
    unsafe_mutations: int = 0


class ReconstructionBenchmarkRunner:
    def run(self, baseline: ReconstructionBaseline, test_cases: list[ReconstructionCase]) -> dict[str, Any]:
        counts = _Counts()
        reports: list[dict[str, Any]] = []
        failure_counts: Counter[str] = Counter()
        for case in test_cases:
            prediction = baseline.predict(case.input)
            reference = case.reference
            predicted = prediction.observation if prediction.supported else None
            counts.supported += prediction.supported
            if not reference.ok:
                counts.expected_failures += 1
                counts.false_successes += bool(predicted and predicted.ok)
            else:
                counts.expected_successes += 1
                counts.false_failures += bool(predicted and not predicted.ok)

            expected_delta: set[str] | None = None
            predicted_delta: set[str] | None = None
            if reference.state_before is not None and reference.state_after is not None:
                counts.state_eligible += 1
                expected_delta = _leaf_changes(reference.state_before, reference.state_after)
                if not expected_delta:
                    counts.expected_no_ops += 1
                predicted_delta = _leaf_changes(case.input.state_before, predicted.state_after) if predicted and predicted.state_after is not None else set()
                counts.state_tp += len(expected_delta & predicted_delta)
                counts.state_fp += len(predicted_delta - expected_delta)
                counts.state_fn += len(expected_delta - predicted_delta)
                counts.no_op_correct += prediction.supported and (not expected_delta) == (not predicted_delta)
                counts.unsafe_mutations += not expected_delta and bool(predicted_delta)

            checks = {
                "supported": prediction.supported,
                "ok": bool(predicted) and predicted.ok == reference.ok,
                "error_code": bool(predicted) and _error_code(predicted.error) == _error_code(reference.error),
                "data_exact": bool(predicted) and predicted.data == reference.data,
                "state_delta_exact": prediction.supported and expected_delta is not None and predicted_delta == expected_delta,
            }
            counts.ok_correct += checks["ok"]
            counts.error_correct += checks["error_code"]
            counts.data_correct += checks["data_exact"]
            counts.state_delta_exact += checks["state_delta_exact"]
            failures: list[str] = []
            if not prediction.supported:
                failures.append("abstain")
            else:
                if reference.ok and predicted and not predicted.ok:
                    failures.append("false_failure")
                if not reference.ok and predicted and predicted.ok:
                    failures.append("false_success")
                if not checks["error_code"]:
                    failures.append("wrong_error_code")
                if not checks["data_exact"]:
                    failures.append("wrong_data")
                if expected_delta is not None and not checks["state_delta_exact"]:
                    failures.append("wrong_state_delta")
                if expected_delta == set() and bool(predicted_delta):
                    failures.append("unsafe_mutation")
            failure_counts.update(failures)
            reports.append({"case_id": case.input.case_id, "episode_id": case.input.episode_id, "tool_name": case.input.tool_name, "checks": checks, "failures": failures, "confidence": prediction.confidence, "provenance": list(prediction.provenance), "metadata": prediction.metadata})

        total = len(test_cases)
        precision_denominator = counts.state_tp + counts.state_fp
        recall_denominator = counts.state_tp + counts.state_fn
        has_state_effect_labels = bool(counts.state_tp + counts.state_fp + counts.state_fn)
        precision = counts.state_tp / precision_denominator if precision_denominator else (0.0 if has_state_effect_labels else None)
        recall = counts.state_tp / recall_denominator if recall_denominator else (0.0 if has_state_effect_labels else None)
        state_f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and precision + recall
            else 0.0 if has_state_effect_labels else None
        )
        return {
            "baseline": baseline.name,
            "summary": {
                "cases": total,
                "coverage": counts.supported / total if total else 0.0,
                "ok_accuracy": counts.ok_correct / total if total else 0.0,
                "error_code_accuracy": counts.error_correct / total if total else 0.0,
                "data_exact_match": counts.data_correct / total if total else 0.0,
                "state_effect_precision": precision,
                "state_effect_recall": recall,
                "state_effect_f1": state_f1,
                "state_effect_reference_changes": counts.state_tp + counts.state_fn,
                "state_delta_exact_match": counts.state_delta_exact / counts.state_eligible if counts.state_eligible else 1.0,
                "no_op_accuracy": counts.no_op_correct / counts.state_eligible if counts.state_eligible else 1.0,
                "false_success_rate": counts.false_successes / counts.expected_failures if counts.expected_failures else 0.0,
                "false_failure_rate": counts.false_failures / counts.expected_successes if counts.expected_successes else 0.0,
                "unsafe_mutation_rate": counts.unsafe_mutations / counts.expected_no_ops if counts.expected_no_ops else 0.0,
            },
            "counts": {
                "supported": counts.supported,
                "state_eligible": counts.state_eligible,
                "state_tp": counts.state_tp,
                "state_fp": counts.state_fp,
                "state_fn": counts.state_fn,
                "expected_failures": counts.expected_failures,
                "false_successes": counts.false_successes,
                "expected_successes": counts.expected_successes,
                "false_failures": counts.false_failures,
                "expected_no_ops": counts.expected_no_ops,
                "unsafe_mutations": counts.unsafe_mutations,
            },
            "failure_counts": dict(sorted(failure_counts.items())),
            "cases": reports,
        }
