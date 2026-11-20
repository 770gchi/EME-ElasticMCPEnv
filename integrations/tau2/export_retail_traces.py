#!/usr/bin/env python3
"""Export executable tau2 Retail reference transitions as canonical JSONL.

This file intentionally imports no hybrid_mcp_rl modules so it can run inside the
upstream tau2 virtual environment without installing this project there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

PINNED_TAU2_COMMIT = "19f13ea3f5fba8b4c4d272d1353590f29dc53062"
SCHEMA_VERSION = 1


def _git_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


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


def _referenced_ids(arguments: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key, value in arguments.items():
        if key.endswith("_id") and isinstance(value, str):
            ids.add(value)
        elif key.endswith("_ids") and isinstance(value, list):
            ids.update(str(item) for item in value)
    return ids


def _project_state(db: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """Project only entities directly addressable from an action's identifiers."""

    ids = _referenced_ids(arguments)
    orders: dict[str, Any] = {}
    users: dict[str, Any] = {}
    products: dict[str, Any] = {}

    for order_id, order in db.orders.items():
        if order_id in ids:
            orders[order_id] = _jsonable(order)
            user_id = str(order.user_id)
            if user_id in db.users:
                users[user_id] = _jsonable(db.users[user_id])

    for user_id, user in db.users.items():
        if user_id in ids:
            users[user_id] = _jsonable(user)

    for product_id, product in db.products.items():
        variant_ids = set(product.variants)
        if product_id in ids or ids & variant_ids:
            products[product_id] = _jsonable(product)

    return {
        "domain": "tau2_retail",
        "orders": orders,
        "users": users,
        "products": products,
    }


def _parse_result(value: Any) -> dict[str, Any]:
    normalized = _jsonable(value)
    return normalized if isinstance(normalized, dict) else {"result": normalized}


def _task_initial_state(environment: Any, task: Any) -> None:
    initial = task.initial_state
    environment.set_state(
        initialization_data=initial.initialization_data if initial else None,
        initialization_actions=initial.initialization_actions if initial else None,
        message_history=list(initial.message_history or []) if initial else [],
    )


def _export_split(get_environment: Any, get_tasks: Any, split: str) -> tuple[list[dict[str, Any]], dict[str, int], int]:
    events: list[dict[str, Any]] = []
    tool_counts: dict[str, int] = {}
    tasks = sorted(get_tasks(split), key=lambda item: str(item.id))
    for task in tasks:
        environment = get_environment()
        _task_initial_state(environment, task)
        actions = task.evaluation_criteria.actions if task.evaluation_criteria else []
        for index, action in enumerate(actions or []):
            arguments = deepcopy(action.arguments)
            call_id = f"tau2:{split}:{task.id}:{index}"
            evidence_id = call_id
            sequence = index * 2
            before = _project_state(environment.tools.db, arguments)
            error = None
            try:
                result = environment.make_tool_call(action.name, requestor=action.requestor, **arguments)
                data = _parse_result(result)
                ok = True
            except Exception as exc:  # Reference business failures are labels.
                data = {}
                ok = False
                error = {
                    "code": type(exc).__name__,
                    "message": str(exc),
                }
            after = _project_state(environment.tools.db, arguments)
            tool_counts[action.name] = tool_counts.get(action.name, 0) + 1
            events.extend(
                [
                    {
                        "event_id": f"{call_id}:action",
                        "episode_id": f"tau2:{split}:{task.id}",
                        "sequence": sequence,
                        "actor": "agent",
                        "kind": "action",
                        "content": {
                            "call_id": call_id,
                            "tool_name": action.name,
                            "arguments": arguments,
                        },
                        "evidence_id": evidence_id,
                        "schema_version": SCHEMA_VERSION,
                    },
                    {
                        "event_id": f"{call_id}:observation",
                        "episode_id": f"tau2:{split}:{task.id}",
                        "sequence": sequence + 1,
                        "actor": "tool",
                        "kind": "observation",
                        "content": {
                            "call_id": call_id,
                            "ok": ok,
                            "data": data,
                            "error": error,
                            "state_before": before,
                            "state_after": after,
                            "metadata": {
                                "source": "tau2_retail",
                                "source_split": split,
                                "task_id": str(task.id),
                                "action_index": index,
                            },
                        },
                        "evidence_id": evidence_id,
                        "schema_version": SCHEMA_VERSION,
                    },
                ]
            )
    return events, dict(sorted(tool_counts.items())), len(tasks)


def _serialize_jsonl(events: list[dict[str, Any]]) -> bytes:
    return ("".join(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n" for event in events)).encode()


def _environment_contract(get_environment: Any) -> dict[str, Any]:
    """Export only information available to an agent, never the backing database."""

    environment = get_environment()
    tools = environment.tools.get_tools()
    return {
        "domain": "tau2_retail",
        "policy": environment.policy,
        "tools": {name: _jsonable(tool) for name, tool in sorted(tools.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau2-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--build-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--allow-unpinned", action="store_true")
    args = parser.parse_args()

    root = Path(args.tau2_root).resolve()
    source = root / "src"
    if not (source / "tau2/domains/retail/environment.py").is_file():
        raise SystemExit(f"not a tau2 checkout: {root}")
    commit = _git_commit(root)
    if commit != PINNED_TAU2_COMMIT and not args.allow_unpinned:
        raise SystemExit(f"tau2 commit {commit} is not pinned {PINNED_TAU2_COMMIT}; pass --allow-unpinned to export non-comparable data")
    sys.path.insert(0, str(source))

    try:
        from tau2.domains.retail.environment import get_environment, get_tasks
    except ImportError as exc:
        raise SystemExit("tau2 dependencies are unavailable; run this script with `uv run` from the tau2 checkout") from exc

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source": "sierra-research/tau2-bench",
        "source_commit": commit,
        "domain": "retail",
        "state_projection": "referenced_entities_v1",
        "splits": {},
    }
    contract_payload = (json.dumps(_environment_contract(get_environment), indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    (output / "environment.json").write_bytes(contract_payload)
    manifest["environment"] = {
        "path": "environment.json",
        "sha256": hashlib.sha256(contract_payload).hexdigest(),
        "contents": "agent-visible policy and tool schemas; no database records",
    }
    for role, split in (("build", args.build_split), ("test", args.test_split)):
        events, tool_counts, source_tasks = _export_split(get_environment, get_tasks, split)
        payload = _serialize_jsonl(events)
        path = output / f"{role}.jsonl"
        path.write_bytes(payload)
        manifest["splits"][role] = {
            "upstream_split": split,
            "source_tasks": source_tasks,
            "episodes": len({event["episode_id"] for event in events}),
            "transitions": len(events) // 2,
            "tool_counts": tool_counts,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
