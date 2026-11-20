"""Stateful execution harness around a reconstruction world-model baseline."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from .models import ReconstructionInput, ReconstructionPrediction
from .runner import ReconstructionBaseline


@dataclass(frozen=True, slots=True)
class HarnessAction:
    tool_name: str
    arguments: dict[str, Any]
    call_id: str
    expected_state_version: int | None = None

    def __post_init__(self) -> None:
        if not self.tool_name or not isinstance(self.arguments, dict) or not self.call_id:
            raise ValueError("harness action requires tool_name, arguments, and call_id")
        if self.expected_state_version is not None and (
            isinstance(self.expected_state_version, bool)
            or not isinstance(self.expected_state_version, int)
            or self.expected_state_version < 0
        ):
            raise ValueError("expected_state_version must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class HarnessResult:
    supported: bool
    ok: bool
    data: dict[str, Any]
    error: dict[str, Any] | None
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    state_version_before: int
    state_version_after: int
    confidence: float
    provenance: tuple[str, ...]
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported": self.supported,
            "ok": self.ok,
            "data": self.data,
            "error": self.error,
            "state_before": self.state_before,
            "state_after": self.state_after,
            "state_version_before": self.state_version_before,
            "state_version_after": self.state_version_after,
            "confidence": self.confidence,
            "provenance": list(self.provenance),
            "idempotent_replay": self.idempotent_replay,
        }


class StatefulWorldModelHarness:
    """Apply validated predictions to persistent state without any Reference call."""

    def __init__(self, baseline: ReconstructionBaseline, *, episode_id: str, initial_state: dict[str, Any]) -> None:
        if not episode_id or not isinstance(initial_state, dict):
            raise ValueError("episode_id and initial_state are required")
        self.baseline = baseline
        self.episode_id = episode_id
        self._state = deepcopy(initial_state)
        self._version = 0
        self._history: list[dict[str, Any]] = []
        self._calls: dict[str, tuple[HarnessAction, HarnessResult]] = {}
        self._actions: list[dict[str, Any]] = []

    @property
    def state_version(self) -> int:
        return self._version

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self._state)

    def history(self) -> tuple[dict[str, Any], ...]:
        return tuple(deepcopy(self._history))

    def action_sequence(self) -> tuple[dict[str, Any], ...]:
        """Return W2R-ready actions without model response bodies or state copies."""

        return tuple(deepcopy(self._actions))

    def _failure(self, action: HarnessAction, code: str, message: str) -> HarnessResult:
        return HarnessResult(
            supported=False,
            ok=False,
            data={},
            error={"code": code, "message": message},
            state_before=self.snapshot(),
            state_after=self.snapshot(),
            state_version_before=self._version,
            state_version_after=self._version,
            confidence=0.0,
            provenance=(),
        )

    def step(self, action: HarnessAction) -> HarnessResult:
        previous = self._calls.get(action.call_id)
        if previous is not None:
            previous_action, previous_result = previous
            if previous_action != action:
                result = self._failure(action, "idempotency_conflict", "call_id was already used with a different action")
                self._append_event(action, result)
                return result
            value = previous_result.to_dict()
            value["provenance"] = tuple(value["provenance"])
            value["idempotent_replay"] = True
            result = HarnessResult(**value)
            self._append_event(action, result)
            return result
        if action.expected_state_version is not None and action.expected_state_version != self._version:
            result = self._failure(
                action,
                "version_conflict",
                f"expected state version {action.expected_state_version}, current version is {self._version}",
            )
            self._calls[action.call_id] = (action, result)
            self._append_event(action, result)
            return result

        state_before = self.snapshot()
        query = ReconstructionInput(
            case_id=f"{self.episode_id}:{action.call_id}",
            episode_id=self.episode_id,
            call_id=action.call_id,
            tool_name=action.tool_name,
            arguments=deepcopy(action.arguments),
            state_before=state_before,
            history=self.history(),
        )
        prediction: ReconstructionPrediction = self.baseline.predict(query)
        if not prediction.supported or prediction.observation is None:
            reason = str(prediction.metadata.get("reason", "unsupported_prediction"))
            result = self._failure(action, "world_model_abstain", reason)
        else:
            observation = prediction.observation
            valid_payload = (
                isinstance(observation.data, dict)
                and (observation.error is None or isinstance(observation.error, dict))
                and isinstance(observation.state_after, dict)
                and (not observation.ok or observation.error is None)
                and (observation.ok or (isinstance(observation.error, dict) and isinstance(observation.error.get("code"), str)))
            )
            if observation.call_id != action.call_id or not valid_payload:
                result = self._failure(action, "invalid_world_model_observation", "prediction call_id/state_after contract mismatch")
            else:
                state_after = deepcopy(observation.state_after)
                version_after = self._version + int(state_after != state_before)
                result = HarnessResult(
                    supported=True,
                    ok=observation.ok,
                    data=deepcopy(observation.data),
                    error=deepcopy(observation.error),
                    state_before=state_before,
                    state_after=state_after,
                    state_version_before=self._version,
                    state_version_after=version_after,
                    confidence=prediction.confidence,
                    provenance=prediction.provenance,
                )
                self._state = state_after
                self._version = version_after

        self._calls[action.call_id] = (action, result)
        self._append_event(action, result)
        return result

    def _append_event(self, action: HarnessAction, result: HarnessResult) -> None:
        self._history.append(
            {
                "action": {"tool_name": action.tool_name, "arguments": deepcopy(action.arguments)},
                "observation": {"ok": result.ok, "data": deepcopy(result.data), "error": deepcopy(result.error)},
            }
        )
        self._record_action(action, result)

    def _record_action(self, action: HarnessAction, result: HarnessResult) -> None:
        self._actions.append(
            {
                "tool_name": action.tool_name,
                "arguments": deepcopy(action.arguments),
                "call_id": action.call_id,
                "expected_state_version": action.expected_state_version,
                "wm_ok": result.ok,
                "wm_error_code": result.error.get("code") if result.error else None,
            }
        )
