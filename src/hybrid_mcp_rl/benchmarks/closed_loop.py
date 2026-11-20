"""API-free closed-loop benchmark from frozen tasks to independent replay."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from hybrid_mcp_rl.data_generation import generate_dataset
from hybrid_mcp_rl.evaluation import W2RChecker, w2r_episode_from_rollout
from hybrid_mcp_rl.training import AgentAction, ScriptedPolicy, run_world_model_episode

from .baselines import ExactReplayBaseline, RetrievalBaseline
from .dataset import audit_splits, cases_from_trajectories
from .reference_corpus import (
    ClosedLoopEvaluationCase,
    EvaluationAction,
    adversarial_evaluation_cases,
    audit_cases_for_evaluations,
    build_reference_construction_cases,
)
from .runner import ReconstructionBaseline
from .worldbook import DeterministicWorldbookBaseline


def _scripted_actions(actions: tuple[EvaluationAction, ...]) -> tuple[AgentAction, ...]:
    calls = [AgentAction.tool_call(action.tool_name, action.arguments, action.call_id) for action in actions]
    return (*calls, AgentAction.stop("Fixed action sequence completed."))


def default_closed_loop_baselines(build_cases: list[Any]) -> tuple[ReconstructionBaseline, ...]:
    """Return the four no-API environment baselines used by the benchmark."""

    successful_cases = [case for case in build_cases if case.reference.ok]
    return (
        ExactReplayBaseline(build_cases),
        RetrievalBaseline(build_cases),
        DeterministicWorldbookBaseline(
            successful_cases,
            name="deterministic_worldbook_success_only",
        ),
        DeterministicWorldbookBaseline(build_cases),
    )


def _task_family(task: Any) -> tuple[str, str]:
    tools = tuple(dict.fromkeys((*task.required_tools, *task.required_attempted_tools)))
    if len(tools) > 1:
        return f"composition:{'+'.join(tools)}", "ood_composition"
    return f"primitive:{tools[0] if tools else 'none'}", "seen_primitive"


def run_closed_loop_benchmark(
    *,
    seed: int = 20261103,
    evaluation_splits: Iterable[str] = ("validation", "test"),
    baselines: Iterable[ReconstructionBaseline] | None = None,
) -> dict[str, Any]:
    """Evaluate environment models with a fixed agent, then replay in Reference.

    Router-free Reference scenarios are the only construction evidence. The
    scripted policy is fixed across baselines, so differences measure the
    environment model rather than language understanding or planning quality.
    """

    selected_splits = tuple(dict.fromkeys(evaluation_splits))
    if not selected_splits or any(split not in {"validation", "test"} for split in selected_splits):
        raise ValueError("evaluation_splits must contain validation and/or test")
    tasks, trajectories, verification, leakage = generate_dataset(seed)
    trajectory_by_task = {trajectory.task_id: trajectory for trajectory in trajectories}
    eval_tasks = [task for task in tasks if task.lineage.split in selected_splits]
    eval_cases: list[ClosedLoopEvaluationCase] = []
    for task in eval_tasks:
        trajectory = trajectory_by_task[task.task_id]
        actions = tuple(
            EvaluationAction(call.name, call.arguments, call.call_id)
            for message in trajectory.messages
            for call in message.tool_calls
        )
        task_family, family_role = _task_family(task)
        eval_cases.append(ClosedLoopEvaluationCase(task, actions, True, task_family, family_role))
    adversarial_cases = adversarial_evaluation_cases(selected_splits)
    eval_cases.extend(adversarial_cases)
    build_cases, construction_manifest = build_reference_construction_cases()
    eval_cases_by_split = {
        split: [
            *cases_from_trajectories(
                [trajectory_by_task[task.task_id] for task in eval_tasks if task.lineage.split == split]
            ),
            *audit_cases_for_evaluations(
                tuple(item for item in adversarial_cases if item.task.lineage.split == split)
            ),
        ]
        for split in selected_splits
    }
    selected_baselines = tuple(baselines) if baselines is not None else default_closed_loop_baselines(build_cases)
    names = [baseline.name for baseline in selected_baselines]
    if not selected_baselines or len(names) != len(set(names)):
        raise ValueError("at least one uniquely named baseline is required")

    baseline_reports: dict[str, Any] = {}
    for baseline in selected_baselines:
        artifacts = []
        for index, evaluation_case in enumerate(eval_cases):
            policy = ScriptedPolicy(_scripted_actions(evaluation_case.actions))
            artifacts.append(run_world_model_episode(evaluation_case.task, policy, baseline, seed=seed + index))
        w2r = W2RChecker().run(
            [
                w2r_episode_from_rollout(evaluation_case.task, artifact, real_success=evaluation_case.real_success)
                for evaluation_case, artifact in zip(eval_cases, artifacts)
            ]
        )
        w2r_by_run = {episode["metadata"]["run_id"]: episode for episode in w2r["episodes"]}
        episode_reports = []
        for evaluation_case, artifact in zip(eval_cases, artifacts):
            task = evaluation_case.task
            replay = w2r_by_run[artifact.run_id]
            if replay["w2r_success"] != evaluation_case.real_success:
                raise RuntimeError(f"Reference label mismatch for {task.task_id}")
            tool_results = [step.tool_result for step in artifact.steps if step.tool_result is not None]
            episode_reports.append(
                {
                    "task_id": task.task_id,
                    "split": task.lineage.split,
                    "task_family": evaluation_case.task_family,
                    "family_role": evaluation_case.family_role,
                    "real_success": evaluation_case.real_success,
                    "run_id": artifact.run_id,
                    "status": artifact.status,
                    "wm_success": artifact.status == "completed" and artifact.final_evaluation.success,
                    "w2r_success": replay["w2r_success"],
                    "false_success": replay["false_success"],
                    "first_divergence_step": replay["first_divergence_step"],
                    "abstained_calls": sum(
                        isinstance(result.get("error"), dict)
                        and result["error"].get("code") == "world_model_abstain"
                        for result in tool_results
                    ),
                    "failed_calls": sum(not result.get("ok", False) for result in tool_results),
                    "steps": len(artifact.steps),
                    "failure": artifact.failure,
                }
            )
        statuses = Counter(item["status"] for item in episode_reports)
        family_slices = {}
        for role in sorted({item["family_role"] for item in episode_reports}):
            members = [item for item in episode_reports if item["family_role"] == role]
            family_slices[role] = {
                "episodes": len(members),
                "real_success_rate": sum(item["real_success"] for item in members) / len(members),
                "wm_success_rate": sum(item["wm_success"] for item in members) / len(members),
                "w2r_success_rate": sum(item["w2r_success"] for item in members) / len(members),
                "false_success_rate": sum(item["false_success"] for item in members) / max(1, sum(item["wm_success"] for item in members)),
                "observation_divergence_rate": sum(item["first_divergence_step"] is not None for item in members) / len(members),
            }
        baseline_reports[baseline.name] = {
            "summary": {
                "episodes": len(episode_reports),
                "statuses": dict(statuses),
                "wm_success_rate": sum(item["wm_success"] for item in episode_reports) / len(episode_reports),
                "real_success_rate": sum(item["real_success"] for item in episode_reports) / len(episode_reports),
                "w2r_success_rate": w2r["summary"]["w2r_success_rate"],
                "w2r_label_accuracy": sum(item["w2r_success"] == item["real_success"] for item in episode_reports) / len(episode_reports),
                "false_success_rate": w2r["summary"]["false_success_rate"],
                "observation_divergence_rate": w2r["summary"]["observation_divergence_rate"],
                "observation_check_rates": w2r["summary"]["observation_check_rates"],
                "abstained_calls": sum(item["abstained_calls"] for item in episode_reports),
                "failed_calls": sum(item["failed_calls"] for item in episode_reports),
                "family_slices": family_slices,
            },
            "episodes": episode_reports,
        }

    return {
        "schema_version": 1,
        "seed": seed,
        "protocol": {
            "construction_split": "reference_construction_v1",
            "evaluation_splits": list(selected_splits),
            "fixed_policy": "fixed_action_sequences",
            "reference": "router_free_local_program_plus_sandbox",
            "build_cases": len(build_cases),
            "construction_manifest": construction_manifest,
            "evaluation_tasks": len(eval_cases),
            "all_oracle_trajectories_verified": all(report.passed for report in verification),
            "task_split_leakage_audit": leakage.to_dict(),
            "reconstruction_split_audits": {
                split: audit_splits(build_cases, eval_cases_by_split[split]) for split in selected_splits
            },
        },
        "baselines": baseline_reports,
    }
