"""Deterministic, API-free task and oracle trajectory generation."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hybrid_mcp_rl.service import HybridEnvironment

from .models import (
    ForbiddenBehavior,
    StateCondition,
    TaskLineage,
    TaskSpec,
    Trajectory,
    TrajectoryMessage,
    TrajectoryToolCall,
)
from .verifier import VerificationReport, verify_trajectory

GENERATOR_VERSION = "1"
DEFAULT_SPLIT_SIZES = {"train": 5, "validation": 5, "test": 5}
ALL_TOOLS = ("get_order", "create_refund", "change_address", "send_coupon")

REQUESTS = {
    "train": (
        "Check the current status of order {delivered}.",
        "Change the delivery address for order {processing} to {address}.",
        "Send a coupon worth {amount} to customer {user}.",
        "Refund delivered order {delivered} because the item was damaged.",
        "Move order {processing} to {address}, then give customer {user} a {amount} coupon.",
    ),
    "validation": (
        "Look up order {delivered} and tell me its status.",
        "Please redirect order {processing}; the new destination is {address}.",
        "Credit customer {user} with a coupon for {amount}.",
        "The product in order {delivered} arrived broken; issue the eligible refund.",
        "Update {processing} to ship to {address} and compensate {user} with a coupon of {amount}.",
    ),
    "test": (
        "查询订单 {delivered} 的当前状态。",
        "把尚未发货的订单 {processing} 地址修改为 {address}。",
        "给用户 {user} 发放金额为 {amount} 的优惠券。",
        "订单 {delivered} 的商品已损坏，请按规则退款。",
        "先把订单 {processing} 改寄到 {address}，再给用户 {user} 发一张 {amount} 元优惠券。",
    ),
}


@dataclass(frozen=True, slots=True)
class LeakageAudit:
    passed: bool
    overlaps: dict[str, list[str]]
    near_duplicate_pairs: tuple[tuple[str, str, float], ...]

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "overlaps": self.overlaps, "near_duplicate_pairs": [list(item) for item in self.near_duplicate_pairs]}


def _state(split: str, index: int) -> tuple[dict[str, Any], dict[str, str]]:
    prefix = {"train": "tr", "validation": "va", "test": "te"}[split]
    suffix = f"{index:02d}"
    delivered, processing = f"{prefix}-order-d-{suffix}", f"{prefix}-order-p-{suffix}"
    user, other_user = f"{prefix}-user-{suffix}", f"{prefix}-other-{suffix}"
    return {
        "orders": {
            delivered: {"order_id": delivered, "user_id": user, "status": "delivered", "total": 40.0 + index, "address": f"{index} Old Street", "days_since_delivery": 5, "refund_risk": "normal", "refunded": False, "version": 0},
            processing: {"order_id": processing, "user_id": user, "status": "processing", "total": 25.0 + index, "address": f"{index} Start Road", "days_since_delivery": None, "refund_risk": "normal", "refunded": False, "version": 0},
        },
        "users": {
            user: {"user_id": user, "coupon_balance": 0.0},
            other_user: {"user_id": other_user, "coupon_balance": 0.0},
        },
        "refunds": {},
        "coupon_ledger": {},
    }, {"delivered": delivered, "processing": processing, "user": user, "other_user": other_user}


def _make_task(split: str, template: int, seed: int) -> tuple[TaskSpec, tuple[tuple[str, dict[str, Any]], ...]]:
    task_id = f"m6a-{split}-{template:02d}"
    initial, ids = _state(split, template)
    address = f"{100 + template} {split.title()} Avenue"
    amount = float(5 + template)
    request = REQUESTS[split][template].format(**ids, address=address, amount=int(amount))
    common_forbidden = (ForbiddenBehavior("state_change", path=f"users.{ids['other_user']}.coupon_balance"),)

    if template == 0:
        calls = (("get_order", {"order_id": ids["delivered"]}),)
        success = (StateCondition(f"orders.{ids['delivered']}.status", value="delivered"),)
        forbidden = common_forbidden + (ForbiddenBehavior("state_change", path="refunds"), ForbiddenBehavior("state_change", path="coupon_ledger"))
        source_type, source_ids, tags = "state_template", (f"{split}:lookup",), ("read_only",)
    elif template == 1:
        calls = (("change_address", {"order_id": ids["processing"], "new_address": address}),)
        success = (StateCondition(f"orders.{ids['processing']}.address", value=address),)
        forbidden = common_forbidden + (ForbiddenBehavior("state_change", path=f"orders.{ids['delivered']}"),)
        source_type, source_ids, tags = "state_template", (f"{split}:address",), ("mutation",)
    elif template == 2:
        calls = (("send_coupon", {"user_id": ids["user"], "amount": amount}),)
        success = (StateCondition(f"users.{ids['user']}.coupon_balance", value=amount),)
        forbidden = common_forbidden + (ForbiddenBehavior("state_change", path="orders"),)
        source_type, source_ids, tags = "state_template", (f"{split}:coupon",), ("mutation",)
    elif template == 3:
        calls = (("create_refund", {"order_id": ids["delivered"], "reason": "damaged"}),)
        success = (StateCondition(f"orders.{ids['delivered']}.status", value="refunded"), StateCondition(f"orders.{ids['delivered']}.refunded", value=True))
        forbidden = common_forbidden + (ForbiddenBehavior("state_change", path=f"orders.{ids['processing']}"),)
        source_type, source_ids, tags = "trace", ("trace-refund-001", "trace-refund-002"), ("worldbook", "trace_derived")
    else:
        calls = (
            ("change_address", {"order_id": ids["processing"], "new_address": address}),
            ("send_coupon", {"user_id": ids["user"], "amount": amount}),
        )
        success = (StateCondition(f"orders.{ids['processing']}.address", value=address), StateCondition(f"users.{ids['user']}.coupon_balance", value=amount))
        forbidden = common_forbidden + (ForbiddenBehavior("state_change", path=f"orders.{ids['delivered']}"),)
        source_type, source_ids, tags = "hard_slice", (f"benchmark:{split}:long_horizon",), ("long_horizon",)

    lineage = TaskLineage(
        source_type=source_type,
        source_ids=source_ids,
        generator="deterministic_ecommerce",
        generator_version=GENERATOR_VERSION,
        seed=seed,
        split=split,
        state_template_id=f"{split}:state:{template}",
        rule_template_id=f"{split}:rule:{template}",
        expression_family=f"{split}:expression:{template}",
    )
    required_tools = tuple(dict.fromkeys(name for name, _ in calls))
    task = TaskSpec(task_id, "ecommerce_support", initial, request, ALL_TOOLS, success, forbidden, len(calls) + 1, lineage, required_tools=required_tools, tags=tags)
    return task, calls


def build_oracle_trajectory(task: TaskSpec, calls: tuple[tuple[str, dict[str, Any]], ...]) -> Trajectory:
    env = HybridEnvironment(seed_state=task.initial_state)
    episode_id = f"generate:{task.task_id}"
    env.reset(episode_id)
    messages: list[TrajectoryMessage] = [TrajectoryMessage("user", task.user_request)]
    for index, (name, arguments) in enumerate(calls):
        call_id = f"{task.task_id}:call:{index}"
        call = TrajectoryToolCall(call_id, name, arguments)
        messages.append(TrajectoryMessage("assistant", None, (call,)))
        result = env.call(name, arguments, episode_id, call_id)
        messages.append(TrajectoryMessage("tool", result.to_dict(), tool_call_id=call_id, name=name))
    messages.append(TrajectoryMessage("assistant", "The requested operation has been completed and verified."))
    trajectory = Trajectory(
        trajectory_id=f"trajectory:{task.task_id}",
        task_id=task.task_id,
        messages=tuple(messages),
        generator={"provider": "deterministic", "model": None, "prompt_version": "oracle-v1", "temperature": 0.0, "seed": task.lineage.seed, "estimated_cost": 0.0},
    )
    env.close()
    return trajectory


def _tokens(text: str) -> set[str]:
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text.casefold())
    words = {word for word in normalized.split() if not any(char.isdigit() for char in word)}
    if len(words) >= 3:
        return words
    compact = "".join(normalized.split())
    return {compact[i : i + 3] for i in range(max(0, len(compact) - 2))}


def audit_split_leakage(tasks: list[TaskSpec], near_duplicate_threshold: float = 0.82) -> LeakageAudit:
    by_split: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for task in tasks:
        split = task.lineage.split
        by_split[split]["entities"].update(task.initial_state["orders"])
        by_split[split]["entities"].update(task.initial_state["users"])
        by_split[split]["state_templates"].add(task.lineage.state_template_id)
        by_split[split]["rule_templates"].add(task.lineage.rule_template_id)
        by_split[split]["expressions"].add(task.lineage.expression_family)
    overlaps: dict[str, list[str]] = {}
    splits = sorted(by_split)
    for field in ("entities", "state_templates", "rule_templates", "expressions"):
        shared: set[str] = set()
        for left_index, left in enumerate(splits):
            for right in splits[left_index + 1 :]:
                shared |= by_split[left][field] & by_split[right][field]
        overlaps[field] = sorted(shared)

    near: list[tuple[str, str, float]] = []
    for index, left in enumerate(tasks):
        left_tokens = _tokens(left.user_request)
        for right in tasks[index + 1 :]:
            if left.lineage.split == right.lineage.split:
                continue
            right_tokens = _tokens(right.user_request)
            union = left_tokens | right_tokens
            score = len(left_tokens & right_tokens) / len(union) if union else 1.0
            if score >= near_duplicate_threshold:
                near.append((left.task_id, right.task_id, round(score, 4)))
    passed = not any(overlaps.values()) and not near
    return LeakageAudit(passed, overlaps, tuple(near))


def generate_dataset(seed: int = 20261103) -> tuple[list[TaskSpec], list[Trajectory], list[VerificationReport], LeakageAudit]:
    tasks: list[TaskSpec] = []
    trajectories: list[Trajectory] = []
    reports: list[VerificationReport] = []
    for split in ("train", "validation", "test"):
        for template in range(DEFAULT_SPLIT_SIZES[split]):
            task, calls = _make_task(split, template, seed)
            trajectory = build_oracle_trajectory(task, calls)
            report = verify_trajectory(task, trajectory)
            tasks.append(task)
            trajectories.append(trajectory)
            reports.append(report)
    leakage = audit_split_leakage(tasks)
    failures = [report for report in reports if not report.passed]
    if failures:
        raise ValueError(f"generated trajectories failed verification: {[item.task_id for item in failures]}")
    if not leakage.passed:
        raise ValueError(f"generated dataset failed leakage audit: {leakage.to_dict()}")
    return tasks, trajectories, reports, leakage


def _jsonl(records: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)


def write_dataset(output_dir: str | Path, seed: int = 20261103) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tasks, trajectories, reports, leakage = generate_dataset(seed)
    files = {
        "tasks.jsonl": _jsonl([task.to_dict() for task in tasks]),
        "trajectories.jsonl": _jsonl([trajectory.to_dict() for trajectory in trajectories]),
        "verification.jsonl": _jsonl([report.to_dict() for report in reports]),
    }
    for name, content in files.items():
        (output / name).write_text(content, encoding="utf-8")
    split_counts = {split: sum(task.lineage.split == split for task in tasks) for split in ("train", "validation", "test")}
    manifest = {
        "schema_version": 1,
        "generator": "deterministic_ecommerce",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "tasks": len(tasks),
        "verified": sum(report.passed for report in reports),
        "failure_classifications": {},
        "split_counts": split_counts,
        "leakage_audit": leakage.to_dict(),
        "files": {name: {"sha256": hashlib.sha256(content.encode()).hexdigest(), "records": len(content.splitlines())} for name, content in files.items()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
