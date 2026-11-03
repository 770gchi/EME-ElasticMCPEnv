import hashlib
import json
from dataclasses import replace
from pathlib import Path

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.data_generation import (
    ForbiddenBehavior,
    TaskSpec,
    Trajectory,
    TrajectoryMessage,
    TrajectoryToolCall,
    audit_split_leakage,
    generate_dataset,
    verify_trajectory,
    write_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "examples/ecommerce_support/tasks/sft_m6a"


def test_frozen_m6a_dataset_is_deterministic_verified_and_hash_matched(tmp_path):
    manifest = json.loads((DATASET / "manifest.json").read_text())
    tasks, trajectories, reports, leakage = generate_dataset(manifest["seed"])
    regenerated = write_dataset(tmp_path, manifest["seed"])

    assert manifest["tasks"] == manifest["verified"] == 15
    assert manifest["split_counts"] == {"train": 5, "validation": 5, "test": 5}
    assert all(report.passed for report in reports)
    assert leakage.passed
    assert {task.lineage.source_type for task in tasks} == {"state_template", "trace", "hard_slice"}
    assert regenerated == manifest
    for filename, details in manifest["files"].items():
        content = (DATASET / filename).read_bytes()
        assert hashlib.sha256(content).hexdigest() == details["sha256"]
        assert len(content.splitlines()) == details["records"]
        assert (tmp_path / filename).read_bytes() == content
    assert len(trajectories) == 15


def test_task_and_trajectory_contracts_round_trip_from_frozen_jsonl():
    raw_task = json.loads((DATASET / "tasks.jsonl").read_text().splitlines()[0])
    raw_trajectory = json.loads((DATASET / "trajectories.jsonl").read_text().splitlines()[0])

    task = TaskSpec.from_dict(raw_task)
    trajectory = Trajectory.from_dict(raw_trajectory)

    assert task.to_dict() == raw_task
    assert trajectory.to_dict() == raw_trajectory
    assert verify_trajectory(task, trajectory).passed


def test_split_leakage_audit_detects_entity_template_and_near_duplicate_leaks():
    tasks, _, _, _ = generate_dataset()
    train = tasks[0]
    leaked_lineage = replace(
        train.lineage,
        split="test",
        state_template_id=train.lineage.state_template_id,
        rule_template_id=train.lineage.rule_template_id,
        expression_family=train.lineage.expression_family,
    )
    leaked = replace(train, task_id="leaked-test", lineage=leaked_lineage)

    report = audit_split_leakage([train, leaked])

    assert not report.passed
    assert report.overlaps["entities"]
    assert report.overlaps["state_templates"]
    assert report.near_duplicate_pairs[0][2] == 1.0


def test_verifier_classifies_tool_schema_observation_and_termination_failures():
    tasks, trajectories, _, _ = generate_dataset()
    task, valid = tasks[0], trajectories[0]
    original_call = valid.messages[1].tool_calls[0]
    bad_call = TrajectoryToolCall(original_call.call_id, original_call.name, {})
    messages = list(valid.messages)
    messages[1] = replace(messages[1], tool_calls=(bad_call,))
    messages[-1] = TrajectoryMessage("tool", {}, tool_call_id="orphan", name="get_order")

    report = verify_trajectory(task, replace(valid, messages=tuple(messages)))
    categories = {issue.category for issue in report.issues}

    assert not report.passed
    assert {"tool_schema", "trajectory_schema", "termination"} <= categories


def test_verifier_rejects_forged_observation_and_failed_success_condition():
    tasks, trajectories, _, _ = generate_dataset()
    task, valid = tasks[1], trajectories[1]
    messages = list(valid.messages)
    forged = dict(messages[2].content)
    forged["ok"] = False
    messages[2] = replace(messages[2], content=forged)
    impossible = replace(task, success_conditions=(replace(task.success_conditions[0], value="wrong address"),))

    report = verify_trajectory(impossible, replace(valid, messages=tuple(messages)))
    categories = {issue.category for issue in report.issues}

    assert not report.passed
    assert {"observation_mismatch", "task_success"} <= categories


def test_verifier_enforces_forbidden_calls_paths_and_max_steps():
    tasks, trajectories, _, _ = generate_dataset()
    task, valid = tasks[2], trajectories[2]
    guarded = replace(
        task,
        max_steps=0,
        forbidden_behaviors=task.forbidden_behaviors
        + (
            ForbiddenBehavior("tool_call", tool_name="send_coupon"),
            ForbiddenBehavior("state_change", path=f"users.{next(iter(task.initial_state['users']))}.coupon_balance"),
        ),
    )

    report = verify_trajectory(guarded, valid)
    codes = {issue.code for issue in report.issues}

    assert not report.passed
    assert {"invalid_max_steps", "max_steps_exceeded", "forbidden_tool_call", "forbidden_state_change"} <= codes


def test_custom_task_initial_state_is_used_by_environment():
    tasks, _, _, _ = generate_dataset()
    task = tasks[-1]
    env = HybridEnvironment(seed_state=task.initial_state)
    snapshot = env.reset("custom-seed")

    assert snapshot == task.initial_state
    assert not ({"ord-100", "ord-400"} & set(snapshot["orders"]))
