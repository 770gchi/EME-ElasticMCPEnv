"""Reproducible baseline policies for online-rollout comparisons."""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Protocol

from hybrid_mcp_rl.data_generation.models import TaskSpec

from .models import AgentAction, RolloutObservation


class Policy(Protocol):
    name: str

    def reset(self, task: TaskSpec, seed: int) -> None: ...

    def act(self, observation: RolloutObservation) -> AgentAction: ...


class ScriptedPolicy:
    name = "scripted"

    def __init__(self, actions: Iterable[AgentAction]) -> None:
        self._source = tuple(actions)
        self._actions: list[AgentAction] = []

    def reset(self, task: TaskSpec, seed: int) -> None:
        self._actions = list(self._source)

    def act(self, observation: RolloutObservation) -> AgentAction:
        return self._actions.pop(0) if self._actions else AgentAction.stop("Done.")


class RuleBasedPolicy:
    name = "rule_based"

    def reset(self, task: TaskSpec, seed: int) -> None:
        actions: list[AgentAction] = []
        if "read_only" in task.tags:
            order_ids = sorted(task.initial_state["orders"])
            referenced = next((condition.path.split(".")[1] for condition in task.success_conditions if condition.path.startswith("orders.")), order_ids[0])
            actions.append(AgentAction.tool_call("get_order", {"order_id": referenced}))
        refunded_orders: set[str] = set()
        for condition in task.success_conditions:
            parts = condition.path.split(".")
            if len(parts) < 3 or condition.operator != "equals":
                continue
            collection, entity_id, field = parts[0], parts[1], parts[2]
            if collection == "orders" and field == "address" and task.initial_state["orders"].get(entity_id, {}).get("address") != condition.value:
                actions.append(AgentAction.tool_call("change_address", {"order_id": entity_id, "new_address": condition.value}))
            elif collection == "users" and field == "coupon_balance":
                before = float(task.initial_state["users"].get(entity_id, {}).get("coupon_balance", 0.0))
                amount = float(condition.value) - before
                if amount:
                    actions.append(AgentAction.tool_call("send_coupon", {"user_id": entity_id, "amount": amount}))
            elif collection == "orders" and field in {"status", "refunded"} and condition.value in {"refunded", True} and entity_id not in refunded_orders:
                refunded_orders.add(entity_id)
                actions.append(AgentAction.tool_call("create_refund", {"order_id": entity_id, "reason": "task requested refund"}))
        actions.append(AgentAction.stop("The requested operation is complete."))
        self._actions = actions

    def act(self, observation: RolloutObservation) -> AgentAction:
        return self._actions.pop(0) if self._actions else AgentAction.stop("Done.")


class RandomPolicy:
    name = "random"

    def reset(self, task: TaskSpec, seed: int) -> None:
        self.task = task
        self.random = random.Random(seed)

    def act(self, observation: RolloutObservation) -> AgentAction:
        if observation.metadata.step >= observation.metadata.max_steps - 1:
            return AgentAction.stop("Stopping at the step limit.")
        choices = ["stop", "text", *self.task.available_tools]
        choice = self.random.choice(choices)
        if choice == "stop":
            return AgentAction.stop("Random policy stopped.")
        if choice == "text":
            return AgentAction.text_response("Random intermediate response.")
        orders = sorted(self.task.initial_state["orders"])
        users = sorted(self.task.initial_state["users"])
        if choice == "get_order":
            arguments = {"order_id": self.random.choice([*orders, "missing-order"])}
        elif choice == "create_refund":
            arguments = {"order_id": self.random.choice(orders), "reason": "random baseline"}
        elif choice == "change_address":
            arguments = {"order_id": self.random.choice(orders), "new_address": f"{self.random.randint(1, 999)} Random Street"}
        else:
            arguments = {"user_id": self.random.choice(users), "amount": self.random.choice([-1.0, 5.0, 60.0])}
        return AgentAction.tool_call(choice, arguments)
