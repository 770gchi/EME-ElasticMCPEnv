"""Versioned online-rollout contracts independent of any RL framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ROLLOUT_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class EpisodeMetadata:
    episode_id: str
    task_id: str
    seed: int
    step: int
    max_steps: int
    state_version: int
    terminated: bool = False
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class RolloutObservation:
    user_message: str
    tools: dict[str, dict[str, Any]]
    last_tool_result: dict[str, Any] | None
    history: tuple[dict[str, Any], ...]
    metadata: EpisodeMetadata

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AgentAction:
    kind: Literal["text", "tool_call", "stop"]
    text: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str | None = None

    @classmethod
    def text_response(cls, text: str) -> "AgentAction":
        return cls("text", text=text)

    @classmethod
    def tool_call(cls, tool_name: str, arguments: dict[str, Any], call_id: str | None = None) -> "AgentAction":
        return cls("tool_call", tool_name=tool_name, arguments=arguments, call_id=call_id)

    @classmethod
    def stop(cls, final_answer: str) -> "AgentAction":
        return cls("stop", text=final_answer)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RewardBreakdown:
    task_success: float = 0.0
    final_state_correctness: float = 0.0
    invalid_call_penalty: float = 0.0
    sandbox_cost: float = 0.0
    unnecessary_step_penalty: float = 0.0
    exploit_penalty: float = 0.0

    @property
    def total(self) -> float:
        return sum(asdict(self).values())

    def to_dict(self) -> dict[str, float]:
        return {**asdict(self), "total": self.total}


@dataclass(frozen=True, slots=True)
class RewardConfig:
    task_success: float = 1.0
    final_state_correctness: float = 0.5
    invalid_call_penalty: float = -0.2
    sandbox_call_cost: float = -0.05
    unnecessary_step_penalty: float = -0.01
    exploit_penalty: float = -1.0


@dataclass(frozen=True, slots=True)
class TaskStateEvaluation:
    success: bool
    correctness: float
    satisfied_conditions: int
    total_conditions: int
    forbidden_violations: tuple[str, ...]
    missing_required_tools: tuple[str, ...] = ()
    missing_required_attempted_tools: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RolloutStep:
    index: int
    observation: dict[str, Any]
    action: dict[str, Any]
    tool_result: dict[str, Any] | None
    route: dict[str, Any] | None
    reward: dict[str, float]
    next_observation: dict[str, Any]
    terminated: bool
    truncated: bool
    termination_reason: str | None


@dataclass(frozen=True, slots=True)
class RolloutArtifact:
    run_id: str
    task_id: str
    episode_id: str
    policy: str
    seed: int
    status: Literal["completed", "truncated", "failed"]
    termination_reason: str
    steps: tuple[RolloutStep, ...]
    total_reward: float
    final_evaluation: TaskStateEvaluation
    initial_state: dict[str, Any]
    final_state: dict[str, Any]
    environment: dict[str, Any]
    failure: dict[str, str] | None = None
    schema_version: int = ROLLOUT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
