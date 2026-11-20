"""Episode and batch runners that produce complete, lineage-rich rollout artifacts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from hybrid_mcp_rl.data_generation.models import TaskSpec

from .episode import OnlineEpisode
from .world_model_episode import WorldModelEpisode
from .models import RewardConfig, RolloutArtifact, RolloutStep
from .policies import Policy


def _run_id(task_id: str, policy: str, seed: int) -> str:
    digest = hashlib.sha256(f"{task_id}:{policy}:{seed}".encode()).hexdigest()[:16]
    return f"rollout-{digest}"


def run_episode(task: TaskSpec, policy: Policy, *, seed: int, reward_config: RewardConfig | None = None) -> RolloutArtifact:
    run_id = _run_id(task.task_id, policy.name, seed)
    episode = OnlineEpisode(task, seed=seed, episode_id=run_id, reward_config=reward_config)
    steps: list[RolloutStep] = []
    failure: dict[str, str] | None = None
    try:
        policy.reset(task, seed)
        while not episode.terminated and not episode.truncated:
            observation = episode.observation()
            action = policy.act(observation)
            next_observation, reward, result, route = episode.step(action)
            steps.append(RolloutStep(len(steps), observation.to_dict(), action.to_dict(), result, route, reward.to_dict(), next_observation.to_dict(), episode.terminated, episode.truncated, episode.termination_reason))
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        episode.termination_reason = "policy_or_runtime_error"

    final_state = episode.environment.store.snapshot(episode.episode_id)
    evaluation = episode.final_evaluation()
    capabilities = episode.environment.capabilities()
    environment = {
        "environment_schema_version": capabilities["environment_schema_version"],
        "state_schema_version": capabilities["state_schema_version"],
        "worldbook_version": episode.environment.simulator.worldbook_version,
        "worldbook_hash": episode.environment.simulator.worldbook_hash,
        "router": capabilities["router"],
        "reward_config": asdict(episode.reward_config),
        "task_lineage": task.to_dict()["lineage"],
    }
    status = "failed" if failure else "truncated" if episode.truncated else "completed"
    artifact = RolloutArtifact(
        run_id=run_id,
        task_id=task.task_id,
        episode_id=episode.episode_id,
        policy=policy.name,
        seed=seed,
        status=status,
        termination_reason=episode.termination_reason or "unknown",
        steps=tuple(steps),
        total_reward=sum(step.reward["total"] for step in steps),
        final_evaluation=evaluation,
        initial_state=episode.initial_state,
        final_state=final_state,
        environment=environment,
        failure=failure,
    )
    episode.close()
    return artifact


def run_world_model_episode(
    task: TaskSpec,
    policy: Policy,
    baseline: Any,
    *,
    seed: int,
    reward_config: RewardConfig | None = None,
) -> RolloutArtifact:
    run_id = _run_id(task.task_id, f"{policy.name}:{baseline.name}", seed)
    episode = WorldModelEpisode(task, baseline, seed=seed, episode_id=run_id, reward_config=reward_config)
    steps: list[RolloutStep] = []
    failure: dict[str, str] | None = None
    try:
        policy.reset(task, seed)
        while not episode.terminated and not episode.truncated:
            observation = episode.observation()
            action = policy.act(observation)
            next_observation, reward, result, route = episode.step(action)
            steps.append(RolloutStep(len(steps), observation.to_dict(), action.to_dict(), result, route, reward.to_dict(), next_observation.to_dict(), episode.terminated, episode.truncated, episode.termination_reason))
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        episode.termination_reason = "policy_or_runtime_error"

    evaluation = episode.final_evaluation()
    status = "failed" if failure else "truncated" if episode.truncated else "completed"
    return RolloutArtifact(
        run_id=run_id,
        task_id=task.task_id,
        episode_id=episode.episode_id,
        policy=policy.name,
        seed=seed,
        status=status,
        termination_reason=episode.termination_reason or "unknown",
        steps=tuple(steps),
        total_reward=sum(step.reward["total"] for step in steps),
        final_evaluation=evaluation,
        initial_state=episode.initial_state,
        final_state=episode.harness.snapshot(),
        environment={
            "kind": "stateful_world_model_harness",
            "baseline": baseline.name,
            "state_schema_version": task.lineage.state_schema_version,
            "task_lineage": task.to_dict()["lineage"],
            "reward_config": asdict(episode.reward_config),
        },
        failure=failure,
    )


def run_batch(tasks: list[TaskSpec], policy_factory: Callable[[TaskSpec], Policy], *, seed: int, reward_config: RewardConfig | None = None) -> dict[str, Any]:
    artifacts = [run_episode(task, policy_factory(task), seed=seed + index, reward_config=reward_config) for index, task in enumerate(tasks)]
    statuses = Counter(artifact.status for artifact in artifacts)
    successes = sum(artifact.final_evaluation.success and artifact.status == "completed" for artifact in artifacts)
    return {
        "schema_version": 1,
        "seed": seed,
        "episodes": len(artifacts),
        "summary": {
            "statuses": dict(statuses),
            "task_successes": successes,
            "task_success_rate": successes / len(artifacts) if artifacts else 0.0,
            "mean_reward": sum(artifact.total_reward for artifact in artifacts) / len(artifacts) if artifacts else 0.0,
            "sandbox_calls": sum(step.tool_result is not None and step.tool_result.get("executor_type") == "sandbox" for artifact in artifacts for step in artifact.steps),
            "invalid_calls": sum(step.reward["invalid_call_penalty"] < 0 for artifact in artifacts for step in artifact.steps),
            "exploit_violations": sum(step.reward["exploit_penalty"] < 0 for artifact in artifacts for step in artifact.steps),
        },
        "artifacts": [artifact.to_dict() for artifact in artifacts],
    }


def write_batch_report(report: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
