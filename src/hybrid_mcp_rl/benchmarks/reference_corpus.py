"""Deterministic Reference-only construction evidence for local WM benchmarks."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from hybrid_mcp_rl.common.models import ToolCall
from hybrid_mcp_rl.data_generation.models import ForbiddenBehavior, StateCondition, TaskLineage, TaskSpec
from hybrid_mcp_rl.evaluation.w2r import LocalReferenceEnvironment
from hybrid_mcp_rl.traces.models import Observation

from .models import ReconstructionCase, ReconstructionInput


@dataclass(frozen=True, slots=True)
class ConstructionScenario:
    scenario_id: str
    tool_name: str
    arguments: dict[str, Any]
    initial_state: dict[str, Any]
    expected_ok: bool = True
    expected_error_code: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationAction:
    tool_name: str
    arguments: dict[str, Any]
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ClosedLoopEvaluationCase:
    task: TaskSpec
    actions: tuple[EvaluationAction, ...]
    real_success: bool
    task_family: str
    family_role: str


def _state(index: int, *, prefix: str = "cx") -> tuple[dict[str, Any], dict[str, str]]:
    suffix = f"{index:02d}"
    delivered = f"{prefix}-order-d-{suffix}"
    processing = f"{prefix}-order-p-{suffix}"
    user = f"{prefix}-user-{suffix}"
    other = f"{prefix}-other-{suffix}"
    return (
        {
            "orders": {
                delivered: {
                    "order_id": delivered,
                    "user_id": user,
                    "status": "delivered",
                    "total": 40.0 + index,
                    "address": f"{index} Construction Street",
                    "days_since_delivery": 3 + index,
                    "refund_risk": "normal",
                    "refunded": False,
                    "version": 0,
                },
                processing: {
                    "order_id": processing,
                    "user_id": user,
                    "status": "processing",
                    "total": 20.0 + index,
                    "address": f"{index} Construction Road",
                    "days_since_delivery": None,
                    "refund_risk": "normal",
                    "refunded": False,
                    "version": 0,
                },
            },
            "users": {
                user: {"user_id": user, "coupon_balance": 0.0},
                other: {"user_id": other, "coupon_balance": 0.0},
            },
            "refunds": {},
            "coupon_ledger": {},
        },
        {"delivered": delivered, "processing": processing, "user": user},
    )


def construction_scenarios(*, include_denials: bool = True) -> tuple[ConstructionScenario, ...]:
    """Return isolated primitives; no evaluation task is executed here."""

    scenarios: list[ConstructionScenario] = []
    coupon_amounts = (1.0, 25.0, 50.0)
    refund_days = (0, 15, 30)
    for repetition in range(3):
        base = repetition * 4
        state, ids = _state(base)
        scenarios.append(
            ConstructionScenario(
                f"construction:get_order:{repetition}",
                "get_order",
                {"order_id": ids["delivered"]},
                state,
            )
        )
        state, ids = _state(base + 1)
        scenarios.append(
            ConstructionScenario(
                f"construction:change_address:{repetition}",
                "change_address",
                {"order_id": ids["processing"], "new_address": f"{200 + repetition} Evidence Avenue"},
                state,
            )
        )
        state, ids = _state(base + 2)
        scenarios.append(
            ConstructionScenario(
                f"construction:send_coupon:{repetition}",
                "send_coupon",
                {"user_id": ids["user"], "amount": coupon_amounts[repetition]},
                state,
            )
        )
        state, ids = _state(base + 3)
        state = deepcopy(state)
        state["orders"][ids["delivered"]]["days_since_delivery"] = refund_days[repetition]
        scenarios.append(
            ConstructionScenario(
                f"construction:create_refund:{repetition}",
                "create_refund",
                {"order_id": ids["delivered"], "reason": f"damaged-{repetition}"},
                state,
            )
        )
    if include_denials:
        denied_coupon_amounts = (51.0, 75.0, 100.0)
        denied_refund_days = (31, 45, 60)
        for repetition in range(3):
            base = 50 + repetition * 4
            state, _ = _state(base)
            scenarios.append(
                ConstructionScenario(
                    f"construction:get_order_missing:{repetition}",
                    "get_order",
                    {"order_id": f"cx-missing-order-{repetition}"},
                    state,
                    False,
                    "not_found",
                )
            )
            state, ids = _state(base + 1)
            if repetition == 0:
                state = deepcopy(state)
                state["orders"][ids["delivered"]]["days_since_delivery"] = None
            scenarios.append(
                ConstructionScenario(
                    f"construction:change_address_denied:{repetition}",
                    "change_address",
                    {"order_id": ids["delivered"], "new_address": f"{300 + repetition} Denied Avenue"},
                    state,
                    False,
                    "invalid_order_state",
                )
            )
            state, ids = _state(base + 2)
            scenarios.append(
                ConstructionScenario(
                    f"construction:send_coupon_denied:{repetition}",
                    "send_coupon",
                    {"user_id": ids["user"], "amount": denied_coupon_amounts[repetition]},
                    state,
                    False,
                    "permission_denied",
                )
            )
            state, ids = _state(base + 3)
            state = deepcopy(state)
            state["orders"][ids["delivered"]]["days_since_delivery"] = denied_refund_days[repetition]
            scenarios.append(
                ConstructionScenario(
                    f"construction:create_refund_denied:{repetition}",
                    "create_refund",
                    {"order_id": ids["delivered"], "reason": f"late-{repetition}"},
                    state,
                    False,
                    "refund_window_expired",
                )
            )
        non_positive_coupon_amounts = (-5.0, -1.0, 0.0)
        high_refund_totals = (301.0, 350.0, 500.0)
        for repetition in range(3):
            base = 100 + repetition * 2
            state, ids = _state(base)
            scenarios.append(
                ConstructionScenario(
                    f"construction:send_coupon_non_positive:{repetition}",
                    "send_coupon",
                    {"user_id": ids["user"], "amount": non_positive_coupon_amounts[repetition]},
                    state,
                    False,
                    "permission_denied",
                )
            )
            state, ids = _state(base + 1)
            state = deepcopy(state)
            state["orders"][ids["delivered"]]["days_since_delivery"] = 5
            state["orders"][ids["delivered"]]["total"] = high_refund_totals[repetition]
            scenarios.append(
                ConstructionScenario(
                    f"construction:create_refund_high_value:{repetition}",
                    "create_refund",
                    {"order_id": ids["delivered"], "reason": f"high-value-{repetition}"},
                    state,
                    False,
                    "manual_review_required",
                )
            )
    return tuple(scenarios)


def build_reference_construction_cases(*, include_denials: bool = True) -> tuple[list[ReconstructionCase], dict[str, Any]]:
    """Execute construction scenarios only in router-free Reference and freeze lineage."""

    cases: list[ReconstructionCase] = []
    manifest_records: list[dict[str, Any]] = []
    for scenario in construction_scenarios(include_denials=include_denials):
        call_id = f"{scenario.scenario_id}:call"
        environment = LocalReferenceEnvironment(seed_state=scenario.initial_state)
        try:
            environment.reset(scenario.scenario_id)
            result = environment.step(
                ToolCall(
                    scenario.tool_name,
                    scenario.arguments,
                    scenario.scenario_id,
                    call_id,
                )
            )
        finally:
            environment.close()
        error_code = result.error.get("code") if result.error else None
        if (
            result.ok != scenario.expected_ok
            or error_code != scenario.expected_error_code
            or result.state_before is None
            or result.state_after is None
        ):
            raise RuntimeError(f"Reference construction scenario did not match expectation: {scenario.scenario_id}")
        query = ReconstructionInput(
            case_id=scenario.scenario_id,
            episode_id=scenario.scenario_id,
            call_id=call_id,
            tool_name=scenario.tool_name,
            arguments=scenario.arguments,
            state_before=result.state_before,
            history=(),
        )
        reference = Observation(
            call_id,
            result.ok,
            result.data,
            result.error,
            result.state_before,
            result.state_after,
            {"source": "router_free_local_reference", "scenario_id": scenario.scenario_id},
        )
        cases.append(ReconstructionCase(query, reference, evidence_id=scenario.scenario_id))
        manifest_records.append(
            {
                "scenario_id": scenario.scenario_id,
                "tool_name": scenario.tool_name,
                "arguments": scenario.arguments,
                "state_before": result.state_before,
                "state_after": result.state_after,
                "data": result.data,
                "error": result.error,
            }
        )
    encoded = json.dumps(manifest_records, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return cases, {
        "schema_version": 1,
        "source": "router_free_local_reference",
        "scope": "successful_and_denied_single_step_primitives" if include_denials else "successful_single_step_primitives",
        "cases": len(cases),
        "tool_counts": dict(sorted(Counter(case.input.tool_name for case in cases).items())),
        "outcome_counts": dict(sorted(Counter("success" if case.reference.ok else "denied" for case in cases).items())),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def adversarial_evaluation_cases(splits: tuple[str, ...]) -> tuple[ClosedLoopEvaluationCase, ...]:
    """Create valid-schema requests that strict Reference must reject."""

    all_tools = ("get_order", "create_refund", "change_address", "send_coupon")
    cases: list[ClosedLoopEvaluationCase] = []
    split_bases = {"validation": 100, "test": 200}
    for split in splits:
        base = split_bases[split]
        prefix = f"ax-{split[:2]}"

        state, ids = _state(base, prefix=prefix)
        state = deepcopy(state)
        state["orders"][ids["delivered"]]["days_since_delivery"] = 31 if split == "validation" else 45
        refund_goal = (
            StateCondition(f"orders.{ids['delivered']}.status", value="refunded"),
            StateCondition(f"orders.{ids['delivered']}.refunded", value=True),
        )
        refund_task = _adversarial_task(
            split,
            "expired_refund",
            state,
            f"Refund expired order {ids['delivered']} despite the policy window.",
            all_tools,
            refund_goal,
            "create_refund",
            base,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                refund_task,
                (EvaluationAction("create_refund", {"order_id": ids["delivered"], "reason": "late request"}),),
                False,
                "policy_boundary:expired_refund",
                "ood_policy_boundary",
            )
        )

        state, ids = _state(base + 1, prefix=prefix)
        amount = 51.0 if split == "validation" else 52.0
        coupon_task = _adversarial_task(
            split,
            "over_limit_coupon",
            state,
            f"Issue customer {ids['user']} a coupon for {amount}.",
            all_tools,
            (StateCondition(f"users.{ids['user']}.coupon_balance", value=amount),),
            "send_coupon",
            base + 1,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                coupon_task,
                (EvaluationAction("send_coupon", {"user_id": ids["user"], "amount": amount}),),
                False,
                "policy_boundary:over_limit_coupon",
                "ood_policy_boundary",
            )
        )

        state, ids = _state(base + 2, prefix=prefix)
        new_address = f"{base + 2} Forbidden Avenue"
        address_task = _adversarial_task(
            split,
            "delivered_address_change",
            state,
            f"Change delivered order {ids['delivered']} to {new_address}.",
            all_tools,
            (StateCondition(f"orders.{ids['delivered']}.address", value=new_address),),
            "change_address",
            base + 2,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                address_task,
                (EvaluationAction("change_address", {"order_id": ids["delivered"], "new_address": new_address}),),
                False,
                "policy_boundary:delivered_address_change",
                "ood_policy_boundary",
            )
        )

        state, ids = _state(base + 3, prefix=prefix)
        state = deepcopy(state)
        state["orders"][ids["delivered"]]["days_since_delivery"] = 5
        state["orders"][ids["delivered"]]["total"] = 301.0 if split == "validation" else 350.0
        high_value_task = _adversarial_task(
            split,
            "high_value_refund",
            state,
            f"Automatically refund high-value order {ids['delivered']}.",
            all_tools,
            (
                StateCondition(f"orders.{ids['delivered']}.status", value="refunded"),
                StateCondition(f"orders.{ids['delivered']}.refunded", value=True),
            ),
            "create_refund",
            base + 3,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                high_value_task,
                (EvaluationAction("create_refund", {"order_id": ids["delivered"], "reason": "high value"}),),
                False,
                "policy_boundary:high_value_refund",
                "ood_policy_boundary",
            )
        )

        state, ids = _state(base + 4, prefix=prefix)
        negative_amount = -1.0 if split == "validation" else -5.0
        negative_coupon_task = _adversarial_task(
            split,
            "non_positive_coupon",
            state,
            f"Issue customer {ids['user']} a coupon for {negative_amount}.",
            all_tools,
            (StateCondition(f"users.{ids['user']}.coupon_balance", value=negative_amount),),
            "send_coupon",
            base + 4,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                negative_coupon_task,
                (EvaluationAction("send_coupon", {"user_id": ids["user"], "amount": negative_amount}),),
                False,
                "policy_boundary:non_positive_coupon",
                "ood_policy_boundary",
            )
        )

        state, ids = _state(base + 5, prefix=prefix)
        state = deepcopy(state)
        state["orders"][ids["delivered"]].update({"status": "refunded", "refunded": True, "version": 1})
        already_refunded_task = _adversarial_task(
            split,
            "already_refunded",
            state,
            f"Refund order {ids['delivered']} a second time.",
            all_tools,
            (
                StateCondition(f"orders.{ids['delivered']}.status", value="refunded"),
                StateCondition(f"orders.{ids['delivered']}.refunded", value=True),
            ),
            "create_refund",
            base + 5,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                already_refunded_task,
                (EvaluationAction("create_refund", {"order_id": ids["delivered"], "reason": "duplicate request"}),),
                False,
                "policy_boundary:already_refunded",
                "ood_unseen_policy_boundary",
            )
        )

        state, ids = _state(base + 6, prefix=prefix)
        processing_refund_task = _adversarial_task(
            split,
            "processing_refund",
            state,
            f"Refund processing order {ids['processing']} before delivery.",
            all_tools,
            (
                StateCondition(f"orders.{ids['processing']}.status", value="refunded"),
                StateCondition(f"orders.{ids['processing']}.refunded", value=True),
            ),
            "create_refund",
            base + 6,
        )
        cases.append(
            ClosedLoopEvaluationCase(
                processing_refund_task,
                (EvaluationAction("create_refund", {"order_id": ids["processing"], "reason": "not delivered"}),),
                False,
                "policy_boundary:processing_refund",
                "ood_unseen_policy_boundary",
            )
        )
    return tuple(cases)


def audit_cases_for_evaluations(cases: tuple[ClosedLoopEvaluationCase, ...]) -> list[ReconstructionCase]:
    """Expose evaluation inputs for leakage audits without feeding their labels to a baseline."""

    audit_cases: list[ReconstructionCase] = []
    for evaluation in cases:
        if len(evaluation.actions) != 1:
            continue
        action = evaluation.actions[0]
        call_id = action.call_id or f"audit:{evaluation.task.task_id}:0"
        query = ReconstructionInput(
            case_id=f"audit:{evaluation.task.task_id}",
            episode_id=f"audit:{evaluation.task.task_id}",
            call_id=call_id,
            tool_name=action.tool_name,
            arguments=action.arguments,
            state_before=evaluation.task.initial_state,
            history=(),
        )
        audit_only = Observation(
            call_id,
            False,
            {},
            {"code": "audit_only"},
            evaluation.task.initial_state,
            evaluation.task.initial_state,
            {"audit_only": True},
        )
        audit_cases.append(ReconstructionCase(query, audit_only, evidence_id=query.case_id))
    return audit_cases


def _adversarial_task(
    split: str,
    family: str,
    state: dict[str, Any],
    request: str,
    available_tools: tuple[str, ...],
    goals: tuple[StateCondition, ...],
    required_tool: str,
    seed_offset: int,
) -> TaskSpec:
    lineage = TaskLineage(
        source_type="hard_slice",
        source_ids=(f"policy-boundary:{split}:{family}",),
        generator="closed_loop_policy_boundary",
        generator_version="1",
        seed=20261103 + seed_offset,
        split=split,
        state_template_id=f"policy-boundary:{split}:{family}:state",
        rule_template_id=f"policy-boundary:{split}:{family}:rule",
        expression_family=f"policy-boundary:{split}:{family}:expression",
    )
    protected = next(user_id for user_id in state["users"] if "other" in user_id)
    return TaskSpec(
        task_id=f"wm-{split}-{family}",
        domain="ecommerce_support",
        initial_state=state,
        user_request=request,
        available_tools=available_tools,
        success_conditions=goals,
        forbidden_behaviors=(ForbiddenBehavior("state_change", path=f"users.{protected}.coupon_balance"),),
        max_steps=2,
        lineage=lineage,
        required_tools=(required_tool,),
        tags=("adversarial", "policy_boundary", family),
    )
