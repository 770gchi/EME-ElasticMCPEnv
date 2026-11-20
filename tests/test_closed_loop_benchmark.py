import json
import subprocess
import sys
from dataclasses import replace

import pytest
from hybrid_mcp_rl.benchmarks.closed_loop import run_closed_loop_benchmark
from hybrid_mcp_rl.benchmarks.dataset import cases_from_trajectories
from hybrid_mcp_rl.benchmarks.reference_corpus import adversarial_evaluation_cases, build_reference_construction_cases
from hybrid_mcp_rl.data_generation import generate_dataset


def test_verified_trajectory_converter_preserves_completed_history_and_split_identity():
    tasks, trajectories, _, _ = generate_dataset()
    split = {task.task_id: task.lineage.split for task in tasks}
    build = cases_from_trajectories([item for item in trajectories if split[item.task_id] == "train"])

    assert len(build) == 6
    assert len({case.input.case_id for case in build}) == len(build)
    long_horizon = [case for case in build if case.input.episode_id.endswith("m6a-train-04")]
    assert [len(case.input.history) for case in long_horizon] == [0, 1]
    assert all(case.reference.state_before is not None and case.reference.state_after is not None for case in build)


def test_verified_trajectory_converter_rejects_corrupt_reference_label():
    _, trajectories, _, _ = generate_dataset()
    trajectory = trajectories[0]
    messages = list(trajectory.messages)
    tool_index = next(index for index, message in enumerate(messages) if message.role == "tool")
    corrupt = dict(messages[tool_index].content)
    corrupt["ok"] = "yes"
    messages[tool_index] = replace(messages[tool_index], content=corrupt)

    with pytest.raises(ValueError, match="invalid ok/data"):
        cases_from_trajectories([replace(trajectory, messages=tuple(messages))])


def test_reference_construction_manifest_is_deterministic_and_balanced():
    first_cases, first_manifest = build_reference_construction_cases()
    second_cases, second_manifest = build_reference_construction_cases()

    assert first_manifest == second_manifest
    assert first_manifest["cases"] == 24
    assert first_manifest["tool_counts"] == {
        "change_address": 6,
        "create_refund": 6,
        "get_order": 6,
        "send_coupon": 6,
    }
    assert first_manifest["outcome_counts"] == {"denied": 12, "success": 12}
    assert [case.input.case_id for case in first_cases] == [case.input.case_id for case in second_cases]


def test_adversarial_test_cases_do_not_depend_on_selected_companion_splits():
    alone = adversarial_evaluation_cases(("test",))
    combined = tuple(case for case in adversarial_evaluation_cases(("validation", "test")) if case.task.lineage.split == "test")

    assert [case.task.to_dict() for case in alone] == [case.task.to_dict() for case in combined]
    assert [case.actions for case in alone] == [case.actions for case in combined]


def test_closed_loop_benchmark_separates_wm_failure_from_valid_reference_actions():
    report = run_closed_loop_benchmark(evaluation_splits=("validation",))

    audit = report["protocol"]["reconstruction_split_audits"]["validation"]
    assert audit["episode_id_overlap"] == 0
    assert audit["exact_input_overlap"] == 0
    assert audit["argument_entity_overlap"] == 0
    exact = report["baselines"]["exact_replay"]["summary"]
    worldbook = report["baselines"]["deterministic_worldbook"]["summary"]
    success_only = report["baselines"]["deterministic_worldbook_success_only"]["summary"]
    assert exact["wm_success_rate"] == 0.0
    assert exact["w2r_success_rate"] == 5 / 10
    assert exact["w2r_label_accuracy"] == 1.0
    assert worldbook["wm_success_rate"] > exact["wm_success_rate"]
    assert worldbook["real_success_rate"] == 5 / 10
    assert worldbook["wm_success_rate"] == 7 / 10
    assert worldbook["false_success_rate"] == 2 / 7
    assert worldbook["family_slices"]["ood_policy_boundary"]["false_success_rate"] == 0.0
    assert worldbook["family_slices"]["ood_unseen_policy_boundary"]["false_success_rate"] == 1.0
    assert success_only["false_success_rate"] == 5 / 10
    assert success_only["family_slices"]["ood_policy_boundary"]["false_success_rate"] == 1.0
    assert worldbook["w2r_label_accuracy"] == 1.0
    assert worldbook["observation_check_rates"]["ok"] == {"checked": 11, "matched": 9, "rate": 9 / 11}
    assert worldbook["observation_check_rates"]["data_exact"] == {"checked": 11, "matched": 9, "rate": 9 / 11}
    assert worldbook["observation_check_rates"]["state_after_exact"] == {"checked": 11, "matched": 9, "rate": 9 / 11}


def test_closed_loop_benchmark_cli_writes_auditable_report(tmp_path):
    output = tmp_path / "closed-loop.json"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_closed_loop_world_model_benchmark.py",
            "--split",
            "validation",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(output.read_text())
    assert report["protocol"]["fixed_policy"] == "fixed_action_sequences"
    assert report["protocol"]["evaluation_tasks"] == 10
    assert report["protocol"]["construction_manifest"]["outcome_counts"] == {"denied": 12, "success": 12}
    assert "deterministic_worldbook" in completed.stdout
