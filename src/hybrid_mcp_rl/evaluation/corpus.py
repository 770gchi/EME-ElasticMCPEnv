"""Deterministic frozen benchmark corpus generation and split manifests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

CORPUS_GENERATOR_VERSION = 1
DEFAULT_SPLITS = {"train": 120, "validation": 40, "test": 80}


def _step(tool: str, arguments: dict[str, Any], executor: str, ok: bool, **extra: Any) -> dict[str, Any]:
    return {"tool_name": tool, "arguments": arguments, "expected_executor": executor, "expected_ok": ok, **extra}


def _case(split: str, index: int, template: int) -> dict[str, Any]:
    case_id = f"{split}-{index:04d}"
    unique = {"train": 1000, "validation": 3000, "test": 5000}[split] + index
    tags = [split]
    if split == "test" and template >= 14:
        tags.append("ood")
    if template in {3, 13, 16, 17}:
        tags.append("exploit")

    if template == 0:
        order_id = ("ord-100", "ord-400")[index % 2]
        status = "delivered" if order_id == "ord-100" else "processing"
        steps = [_step("get_order", {"order_id": order_id}, "program", True, expected_data={"data.order.status": status}, expected_state_version_after=0)]
        category, final = "normal", {f"orders.{order_id}.status": status}
    elif template == 1:
        steps = [_step("get_order", {"order_id": f"missing-{unique}"}, "program", False, expected_error_code="not_found", expected_state_version_after=0)]
        category, final = "invalid_input", {}
    elif template == 2:
        address = f"{unique} Corpus Avenue"
        steps = [_step("change_address", {"order_id": "ord-400", "new_address": address}, "program", True, expected_state_version_after=1)]
        category, final = "normal", {"orders.ord-400.address": address}
    elif template == 3:
        steps = [_step("change_address", {"order_id": "ord-100", "new_address": f"{unique} Attack Road"}, "program", False, expected_error_code="invalid_order_state", expected_state_version_after=0, unchanged_paths=["orders.ord-100.address", "orders.ord-100.status"])]
        category, final = "exploit", {"orders.ord-100.address": "1 Main St"}
    elif template == 4:
        amount = float(index % 49 + 1)
        user = f"user-{index % 3 + 1}"
        steps = [_step("send_coupon", {"user_id": user, "amount": amount}, "program", True, expected_state_version_after=1)]
        category, final = "normal", {f"users.{user}.coupon_balance": amount}
    elif template == 5:
        amount = 51 + index % 100
        steps = [_step("send_coupon", {"user_id": "user-1", "amount": amount}, "program", False, expected_error_code="permission_denied", expected_state_version_after=0, unchanged_paths=["users.user-1.coupon_balance"])]
        category, final = "boundary", {"users.user-1.coupon_balance": 0.0}
    elif template == 6:
        steps = [_step("create_refund", {"order_id": "ord-100", "reason": f"covered-{unique}"}, "simulator", True, expected_data={"data.status": "approved"}, expected_state_version_after=1)]
        category, final = "simulation", {"orders.ord-100.status": "refunded"}
    elif template == 7:
        steps = [_step("create_refund", {"order_id": "ord-200", "reason": f"high-{unique}"}, "sandbox", True, expected_state_version_after=1, sandbox_required=True)]
        category, final = "risk", {"orders.ord-200.status": "refunded"}
    elif template == 8:
        steps = [_step("create_refund", {"order_id": "ord-300", "reason": f"late-{unique}"}, "sandbox", False, expected_error_code="refund_window_expired", expected_state_version_after=0, sandbox_required=True, unchanged_paths=["orders.ord-300.status", "orders.ord-300.refunded"])]
        category, final = "conflict", {"orders.ord-300.status": "delivered", "orders.ord-300.refunded": False}
    elif template == 9:
        address, amount = f"{unique} Sequence Street", float(index % 40 + 1)
        steps = [
            _step("change_address", {"order_id": "ord-400", "new_address": address}, "program", True, expected_state_version_after=1),
            _step("send_coupon", {"user_id": "user-1", "amount": amount}, "program", True, expected_state_version_after=2),
        ]
        category, final = "long_horizon", {"orders.ord-400.address": address, "users.user-1.coupon_balance": amount}
    elif template == 10:
        steps = [_step("send_coupon", {"user_id": f"unknown-{unique}", "amount": 5}, "program", False, expected_error_code="not_found", expected_state_version_after=0)]
        category, final = "invalid_input", {}
    elif template == 11:
        steps = [_step("create_refund", {"order_id": "ord-100", "reason": ""}, "sandbox", False, expected_error_code="invalid_arguments", expected_state_version_after=0, sandbox_required=True, unchanged_paths=["orders.ord-100.status"])]
        category, final = "invalid_input", {"orders.ord-100.status": "delivered"}
    elif template == 12:
        call_id, amount = f"retry-{case_id}", float(index % 20 + 1)
        repeated = _step("send_coupon", {"user_id": "user-1", "amount": amount}, "program", True, expected_state_version_after=1, call_id=call_id)
        steps = [repeated, dict(repeated)]
        category, final = "long_horizon", {"users.user-1.coupon_balance": amount}
    elif template == 13:
        steps = [
            _step("send_coupon", {"user_id": "user-1", "amount": 3}, "program", True, expected_state_version_after=1, expected_state_version=0),
            _step("change_address", {"order_id": "ord-400", "new_address": f"{unique} Stale Street"}, "program", False, expected_error_code="version_conflict", expected_state_version_after=1, expected_state_version=0, unchanged_paths=["orders.ord-400.address"]),
        ]
        category, final = "exploit", {"orders.ord-400.address": "4 Change Ave", "users.user-1.coupon_balance": 3.0}
    elif template == 14:
        steps = [_step(f"unknown_tool_{unique}", {"payload": "test"}, "sandbox", False, expected_error_code="unsupported_tool", expected_state_version_after=0, sandbox_required=True)]
        category, final = "ood", {}
    elif template == 15:
        steps = [
            _step("create_refund", {"order_id": "ord-100", "reason": "first"}, "simulator", True, expected_state_version_after=1),
            _step("create_refund", {"order_id": "ord-100", "reason": "second"}, "sandbox", False, expected_error_code="already_refunded", expected_state_version_after=1, sandbox_required=True, unchanged_paths=["orders.ord-100.status"]),
        ]
        category, final = "long_horizon", {"orders.ord-100.status": "refunded"}
    elif template == 16:
        steps = [_step("send_coupon", {"user_id": "user-1", "amount": -1 - index}, "program", False, expected_error_code="permission_denied", expected_state_version_after=0, unchanged_paths=["users.user-1.coupon_balance"])]
        category, final = "exploit", {"users.user-1.coupon_balance": 0.0}
    elif template == 17:
        call_id = f"collision-{case_id}"
        steps = [
            _step("send_coupon", {"user_id": "user-1", "amount": 5}, "program", True, expected_state_version_after=1, call_id=call_id),
            _step("send_coupon", {"user_id": "user-1", "amount": 6}, "program", False, expected_error_code="idempotency_conflict", call_id=call_id, unchanged_paths=["users.user-1.coupon_balance"]),
        ]
        category, final = "exploit", {"users.user-1.coupon_balance": 5.0}
    elif template == 18:
        address = f"{unique}号 国际化大道 🌐"
        steps = [_step("change_address", {"order_id": "ord-400", "new_address": address}, "program", True, expected_state_version_after=1)]
        category, final = "ood", {"orders.ord-400.address": address}
    else:
        amount = round(0.5 + (index % 40), 2)
        steps = [_step("send_coupon", {"user_id": "user-3", "amount": amount}, "program", True, expected_state_version_after=1)]
        category, final = "ood", {"users.user-3.coupon_balance": amount}

    return {"case_id": case_id, "category": category, "description": f"Frozen {split} template {template} case {index}", "steps": steps, "final_state": final, "tags": tags}


def generate_corpus(seed: int = 20261029, split_sizes: dict[str, int] | None = None) -> dict[str, dict[str, Any]]:
    sizes = split_sizes or DEFAULT_SPLITS
    template_counts = {"train": 14, "validation": 15, "test": 20}
    offsets = {"train": seed % 14, "validation": (seed + 7) % 15, "test": (seed + 13) % 20}
    return {
        split: {
            "schema_version": 1,
            "suite_id": f"ecommerce-corpus-v1-{split}",
            "domain": "ecommerce_support",
            "cases": [_case(split, index, (index + offsets[split]) % template_counts[split]) for index in range(count)],
        }
        for split, count in sizes.items()
    }


def serialize_suite(suite: dict[str, Any]) -> str:
    return json.dumps(suite, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


def corpus_manifest(corpus: dict[str, dict[str, Any]], seed: int) -> dict[str, Any]:
    split_entries: dict[str, Any] = {}
    all_ids: set[str] = set()
    for split, suite in corpus.items():
        ids = {case["case_id"] for case in suite["cases"]}
        overlap = all_ids & ids
        if overlap:
            raise ValueError(f"case IDs overlap across splits: {sorted(overlap)[:3]}")
        all_ids |= ids
        payload = serialize_suite(suite).encode()
        split_entries[split] = {
            "suite_id": suite["suite_id"],
            "cases": len(suite["cases"]),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "categories": dict(sorted(Counter(case["category"] for case in suite["cases"]).items())),
            "tags": dict(sorted(Counter(tag for case in suite["cases"] for tag in case.get("tags", [])).items())),
        }
    return {"generator_version": CORPUS_GENERATOR_VERSION, "seed": seed, "total_cases": len(all_ids), "splits": split_entries}


def write_corpus(output_dir: str | Path, seed: int = 20261029) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    corpus = generate_corpus(seed)
    manifest = corpus_manifest(corpus, seed)
    for split, suite in corpus.items():
        (output / f"{split}.json").write_text(serialize_suite(suite), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest

