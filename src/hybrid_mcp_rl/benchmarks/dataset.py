"""Convert canonical episode traces into leakage-safe reconstruction cases."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from hybrid_mcp_rl.data_generation.models import Trajectory
from hybrid_mcp_rl.traces.models import EpisodeTrace, Observation, TraceEvent
from hybrid_mcp_rl.traces.validation import validate_episode

from .models import ReconstructionCase, ReconstructionInput


def input_fingerprint(query: ReconstructionInput) -> str:
    payload = json.dumps(
        {"tool_name": query.tool_name, "arguments": query.arguments, "state_before": query.state_before},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _argument_entity_ids(arguments: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for key, value in arguments.items():
        if key.endswith("_id") and isinstance(value, str):
            result.add(value)
        elif key.endswith("_ids") and isinstance(value, list):
            result.update(str(item) for item in value)
    return result


def audit_splits(build_cases: list[ReconstructionCase], test_cases: list[ReconstructionCase]) -> dict[str, Any]:
    build_inputs = {input_fingerprint(case.input) for case in build_cases}
    test_inputs = {input_fingerprint(case.input) for case in test_cases}
    build_evidence = {case.evidence_id for case in build_cases if case.evidence_id}
    test_evidence = {case.evidence_id for case in test_cases if case.evidence_id}
    build_episodes = {case.input.episode_id for case in build_cases}
    test_episodes = {case.input.episode_id for case in test_cases}
    build_entities = set().union(*(_argument_entity_ids(case.input.arguments) for case in build_cases)) if build_cases else set()
    test_entities = set().union(*(_argument_entity_ids(case.input.arguments) for case in test_cases)) if test_cases else set()
    overlapping_inputs = build_inputs & test_inputs
    overlapping_entities = build_entities & test_entities
    return {
        "build_cases": len(build_cases),
        "test_cases": len(test_cases),
        "exact_input_overlap": len(overlapping_inputs),
        "test_exact_input_overlap_rate": sum(input_fingerprint(case.input) in build_inputs for case in test_cases) / len(test_cases) if test_cases else 0.0,
        "episode_id_overlap": len(build_episodes & test_episodes),
        "evidence_id_overlap": len(build_evidence & test_evidence),
        "argument_entity_overlap": len(overlapping_entities),
        "test_argument_entity_overlap_rate": len(overlapping_entities) / len(test_entities) if test_entities else 0.0,
        "build_only_tools": sorted({case.input.tool_name for case in build_cases} - {case.input.tool_name for case in test_cases}),
        "test_only_tools": sorted({case.input.tool_name for case in test_cases} - {case.input.tool_name for case in build_cases}),
    }


def cases_from_traces(traces: list[EpisodeTrace]) -> list[ReconstructionCase]:
    cases: list[ReconstructionCase] = []
    seen_case_ids: set[str] = set()
    for trace in traces:
        report = validate_episode(trace)
        if not report.valid:
            messages = "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues if issue.severity == "error")
            raise ValueError(f"invalid episode {trace.episode_id}: {messages}")

        actions: dict[str, TraceEvent] = {}
        completed_history: list[dict[str, Any]] = []
        for event in trace.events:
            if event.kind == "action":
                actions[event.content["call_id"]] = event
                continue
            if event.kind != "observation":
                continue

            reference = Observation.from_dict(event.content)
            action = actions[reference.call_id]
            case_id = event.evidence_id or action.evidence_id or f"{trace.episode_id}:{reference.call_id}"
            if case_id in seen_case_ids:
                case_id = f"{case_id}:{event.sequence}"
            seen_case_ids.add(case_id)
            query = ReconstructionInput(
                case_id=case_id,
                episode_id=trace.episode_id,
                call_id=reference.call_id,
                tool_name=action.content["tool_name"],
                arguments=action.content["arguments"],
                state_before=reference.state_before,
                history=tuple(completed_history),
            )
            cases.append(ReconstructionCase(query, reference, event.evidence_id or action.evidence_id))
            completed_history.append(
                {
                    "action": {"tool_name": query.tool_name, "arguments": query.arguments},
                    "observation": {"ok": reference.ok, "data": reference.data, "error": reference.error},
                }
            )
    return cases


def cases_from_trajectories(trajectories: list[Trajectory]) -> list[ReconstructionCase]:
    """Convert verified task trajectories into reconstruction build/eval cases.

    Assistant calls remain separate from tool observations, and only completed
    prior calls enter history. Missing state snapshots are never inferred.
    """

    cases: list[ReconstructionCase] = []
    seen_case_ids: set[str] = set()
    for trajectory in trajectories:
        pending: dict[str, tuple[str, dict[str, Any]]] = {}
        history: list[dict[str, Any]] = []
        for message in trajectory.messages:
            for call in message.tool_calls:
                if call.call_id in pending:
                    raise ValueError(f"duplicate tool call id in trajectory {trajectory.trajectory_id}: {call.call_id}")
                pending[call.call_id] = (call.name, call.arguments)
            if message.role != "tool":
                continue
            if not message.tool_call_id or message.tool_call_id not in pending:
                raise ValueError(f"orphan tool observation in trajectory {trajectory.trajectory_id}")
            if not isinstance(message.content, dict):
                raise ValueError(f"tool observation must be an object in trajectory {trajectory.trajectory_id}")
            tool_name, arguments = pending.pop(message.tool_call_id)
            content = message.content
            if content.get("call_id") != message.tool_call_id:
                raise ValueError(f"tool observation call id mismatch in trajectory {trajectory.trajectory_id}")
            if content.get("tool_name") != tool_name:
                raise ValueError(f"tool observation name mismatch in trajectory {trajectory.trajectory_id}")
            if not isinstance(content.get("state_before"), dict) or not isinstance(content.get("state_after"), dict):
                raise ValueError(f"tool observation lacks state snapshots in trajectory {trajectory.trajectory_id}")
            if not isinstance(content.get("ok"), bool) or not isinstance(content.get("data"), dict):
                raise ValueError(f"tool observation has invalid ok/data in trajectory {trajectory.trajectory_id}")
            if content.get("error") is not None and not isinstance(content.get("error"), dict):
                raise ValueError(f"tool observation has invalid error in trajectory {trajectory.trajectory_id}")
            if content["ok"] == (content.get("error") is not None):
                raise ValueError(f"tool observation has inconsistent ok/error in trajectory {trajectory.trajectory_id}")
            case_id = f"{trajectory.trajectory_id}:{message.tool_call_id}"
            if case_id in seen_case_ids:
                raise ValueError(f"duplicate reconstruction case id: {case_id}")
            seen_case_ids.add(case_id)
            observation = Observation(
                call_id=message.tool_call_id,
                ok=content["ok"],
                data=content["data"],
                error=content.get("error"),
                state_before=content["state_before"],
                state_after=content["state_after"],
                metadata={"source": "verified_trajectory", "trajectory_id": trajectory.trajectory_id},
            )
            query = ReconstructionInput(
                case_id=case_id,
                episode_id=trajectory.trajectory_id,
                call_id=message.tool_call_id,
                tool_name=tool_name,
                arguments=arguments,
                state_before=content["state_before"],
                history=tuple(history),
            )
            cases.append(ReconstructionCase(query, observation, evidence_id=case_id))
            history.append(
                {
                    "action": {"tool_name": tool_name, "arguments": arguments},
                    "observation": {"ok": observation.ok, "data": observation.data, "error": observation.error},
                }
            )
        if pending:
            raise ValueError(f"unanswered tool calls in trajectory {trajectory.trajectory_id}: {sorted(pending)}")
    return cases
