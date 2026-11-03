#!/usr/bin/env python3
"""Run scripted, random, and rule-based policies on the frozen M6-A tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hybrid_mcp_rl.data_generation import generate_dataset
from hybrid_mcp_rl.training import AgentAction, RandomPolicy, RuleBasedPolicy, ScriptedPolicy, run_batch


def scripted_actions(trajectory):
    actions = []
    for message in trajectory.messages:
        for call in message.tool_calls:
            actions.append(AgentAction.tool_call(call.name, call.arguments, call.call_id))
    actions.append(AgentAction.stop("The scripted trajectory is complete."))
    return actions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="work/m7a_baselines.json")
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    tasks, trajectories, _, _ = generate_dataset(args.seed)
    scripts = {trajectory.task_id: scripted_actions(trajectory) for trajectory in trajectories}
    reports = {
        "scripted": run_batch(tasks, lambda task: ScriptedPolicy(scripts[task.task_id]), seed=args.seed),
        "random": run_batch(tasks, lambda task: RandomPolicy(), seed=args.seed),
        "rule_based": run_batch(tasks, lambda task: RuleBasedPolicy(), seed=args.seed),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({name: report["summary"] for name, report in reports.items()}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
