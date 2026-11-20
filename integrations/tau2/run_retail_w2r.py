#!/usr/bin/env python3
"""Replay candidate Retail actions and score them with tau2's official evaluator.

This script intentionally imports tau2 only inside ``main`` so repository tests
can exercise its validation and aggregation helpers without installing tau2.
Run it with the pinned upstream checkout's Python environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

PINNED_TAU2_COMMIT = "19f13ea3f5fba8b4c4d272d1353590f29dc53062"
SCHEMA_VERSION = 1


def _git_commit(root: Path) -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _validate_input(value: dict[str, Any], *, expected_commit: str = PINNED_TAU2_COMMIT) -> list[dict[str, Any]]:
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported tau2 W2R input schema")
    if value.get("source_commit") != expected_commit:
        raise ValueError("W2R input source_commit does not match the tau2 checkout")
    if value.get("domain") != "retail":
        raise ValueError("only the tau2 Retail domain is supported")
    episodes = value.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("W2R input requires at least one episode")
    ids: set[str] = set()
    for episode in episodes:
        if not isinstance(episode, dict) or not isinstance(episode.get("task_id"), (str, int)):
            raise ValueError("each W2R episode requires a task_id")
        task_id = str(episode["task_id"])
        if task_id in ids:
            raise ValueError(f"duplicate W2R task_id: {task_id}")
        ids.add(task_id)
        if not isinstance(episode.get("wm_success"), bool):
            raise ValueError(f"wm_success must be boolean for task {task_id}")
        actions = episode.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError(f"actions must be a non-empty list for task {task_id}")
        for action in actions:
            allowed = {"tool_name", "arguments", "call_id", "requestor", "wm_ok", "wm_error_code"}
            if not isinstance(action, dict) or set(action) - allowed:
                raise ValueError(f"invalid action fields for task {task_id}")
            if not isinstance(action.get("tool_name"), str) or not isinstance(action.get("arguments"), dict):
                raise ValueError(f"action requires tool_name and arguments for task {task_id}")
            if action.get("requestor", "assistant") not in {"assistant", "user"}:
                raise ValueError(f"invalid action requestor for task {task_id}")
            if action.get("wm_ok") is not None and not isinstance(action["wm_ok"], bool):
                raise ValueError(f"wm_ok must be boolean or null for task {task_id}")
            if action.get("wm_error_code") is not None:
                raise ValueError("tau2 ToolMessage exposes an error boolean, not a canonical error code")
    return episodes


def _initial_state(environment: Any, task: Any) -> list[Any]:
    initial = task.initial_state
    initialization_data = initial.initialization_data if initial else None
    initialization_actions = initial.initialization_actions if initial else None
    history = list(initial.message_history or []) if initial else []
    environment.set_state(
        initialization_data=initialization_data,
        initialization_actions=initialization_actions,
        message_history=history,
    )
    return history


def _evaluate_episode(
    episode: dict[str, Any],
    task: Any,
    *,
    get_environment: Any,
    environment_evaluator: Any,
    assistant_message: Any,
    user_message: Any,
    tool_call: Any,
) -> dict[str, Any]:
    environment = get_environment()
    trajectory = _initial_state(environment, task)
    action_reports: list[dict[str, Any]] = []
    first_divergence: int | None = None
    for index, action in enumerate(episode["actions"]):
        requestor = action.get("requestor", "assistant")
        call_id = action.get("call_id") or f"w2r:{task.id}:{index}"
        call = tool_call(
            id=call_id,
            name=action["tool_name"],
            arguments=action["arguments"],
            requestor=requestor,
        )
        message_type = assistant_message if requestor == "assistant" else user_message
        trajectory.append(message_type(id=f"message:{call_id}", role=requestor, tool_calls=[call]))
        response = environment.get_response(call)
        trajectory.append(response)
        reference_ok = not bool(response.error)
        checks: dict[str, bool] = {}
        if action.get("wm_ok") is not None:
            checks["ok"] = reference_ok == action["wm_ok"]
        diverged = bool(checks) and not all(checks.values())
        if diverged and first_divergence is None:
            first_divergence = index
        action_reports.append(
            {
                "index": index,
                "tool_name": action["tool_name"],
                "requestor": requestor,
                "reference_ok": reference_ok,
                "observation_checks": checks,
                "diverged": diverged,
            }
        )

    reward = environment_evaluator.calculate_reward(
        environment_constructor=get_environment,
        task=task,
        full_trajectory=trajectory,
    )
    reward_value = _jsonable(reward)
    raw_db_check = reward_value.get("db_check")
    db_check = raw_db_check or {}
    env_assertions = reward_value.get("env_assertions") or []
    db_match = bool(db_check.get("db_match", True))
    assertions_met = all(bool(check.get("met")) for check in env_assertions)
    environment_evaluable = raw_db_check is not None or bool(env_assertions)
    w2r_success = environment_evaluable and db_match and assertions_met
    real_success = episode.get("real_success")
    if real_success is not None and not isinstance(real_success, bool):
        raise ValueError(f"real_success must be boolean or null for task {task.id}")
    return {
        "task_id": str(task.id),
        "wm_success": episode["wm_success"],
        "real_success": real_success,
        "w2r_success": w2r_success,
        "false_success": episode["wm_success"] and not w2r_success,
        "first_divergence_step": first_divergence,
        "official_environment_reward": reward_value.get("reward"),
        "environment_evaluable": environment_evaluable,
        "db_match": db_match,
        "env_assertions_met": assertions_met,
        "reward_basis": reward_value.get("reward_basis"),
        "reward_breakdown": reward_value.get("reward_breakdown"),
        "actions": action_reports,
        "metadata": episode.get("metadata", {}),
    }


def _report(results: list[dict[str, Any]]) -> dict[str, Any]:
    real = [result for result in results if result["real_success"] is not None]
    real_rate = sum(result["real_success"] for result in real) / len(real) if real else None
    labeled_w2r_rate = sum(result["w2r_success"] for result in real) / len(real) if real else None
    w2r_rate = sum(result["w2r_success"] for result in results) / len(results)
    wm_rate = sum(result["wm_success"] for result in results) / len(results)
    wm_successes = sum(result["wm_success"] for result in results)
    false_successes = sum(result["false_success"] for result in results)
    return {
        "schema_version": SCHEMA_VERSION,
        "summary": {
            "episodes": len(results),
            "real_success_rate": real_rate,
            "wm_success_rate": wm_rate,
            "w2r_success_rate": w2r_rate,
            "w2r_success_rate_real_labeled": labeled_w2r_rate,
            "consistency_ratio": labeled_w2r_rate / real_rate if real_rate and labeled_w2r_rate is not None else None,
            "false_success_rate": false_successes / wm_successes if wm_successes else 0.0,
            "observation_divergence_rate": sum(result["first_divergence_step"] is not None for result in results) / len(results),
        },
        "counts": {
            "real_labeled": len(real),
            "wm_successes": wm_successes,
            "w2r_successes": sum(result["w2r_success"] for result in results),
            "false_successes": false_successes,
            "observation_divergences": sum(result["first_divergence_step"] is not None for result in results),
        },
        "episodes": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau2-root", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args()

    root = Path(args.tau2_root).resolve()
    commit = _git_commit(root)
    if commit != PINNED_TAU2_COMMIT and not args.allow_unpinned:
        raise SystemExit(f"tau2 commit {commit} is not pinned {PINNED_TAU2_COMMIT}")
    source = root / "src"
    if not (source / "tau2/domains/retail/environment.py").is_file():
        raise SystemExit(f"not a tau2 checkout: {root}")
    sys.path.insert(0, str(source))
    # Upstream defaults to DEBUG and tool responses may contain synthetic PII.
    # Set this before importing tau2/loguru so responses never reach our logs.
    os.environ["LOGURU_LEVEL"] = "WARNING"

    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    from tau2.domains.retail.environment import get_environment, get_tasks
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator

    input_path = Path(args.input)
    payload = input_path.read_bytes()
    value = json.loads(payload)
    episodes = _validate_input(value, expected_commit=commit)
    split = value.get("split", "test")
    tasks = {str(task.id): task for task in get_tasks(split)}
    missing = sorted({str(episode["task_id"]) for episode in episodes} - set(tasks))
    if missing:
        raise SystemExit(f"task ids are not in tau2 Retail split {split}: {missing[:5]}")
    results = [
        _evaluate_episode(
            episode,
            tasks[str(episode["task_id"])],
            get_environment=get_environment,
            environment_evaluator=EnvironmentEvaluator,
            assistant_message=AssistantMessage,
            user_message=UserMessage,
            tool_call=ToolCall,
        )
        for episode in episodes
    ]
    report = _report(results)
    report.update(
        {
            "source": "sierra-research/tau2-bench",
            "source_commit": commit,
            "domain": "retail",
            "split": split,
            "evaluator": "tau2.evaluator.evaluator_env.EnvironmentEvaluator",
            "input_sha256": hashlib.sha256(payload).hexdigest(),
        }
    )
    _atomic_json(Path(args.output), report)
    print(json.dumps({"output": args.output, "episodes": len(results), "w2r_successes": report["counts"]["w2r_successes"]}, sort_keys=True))


if __name__ == "__main__":
    main()
