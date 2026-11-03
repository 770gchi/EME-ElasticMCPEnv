"""Run the deterministic MVP routing demonstration without API keys."""

from __future__ import annotations

import json
from pathlib import Path

from hybrid_mcp_rl import HybridEnvironment


def main() -> None:
    episode_id = "demo-episode"
    output = Path("work/demo_calibration.jsonl")
    output.parent.mkdir(exist_ok=True)
    output.unlink(missing_ok=True)
    environment = HybridEnvironment(calibration_path=output)
    environment.reset(episode_id)
    calls = [
        ("get_order", {"order_id": "ord-100"}),
        ("change_address", {"order_id": "ord-400", "new_address": "99 New Avenue"}),
        ("send_coupon", {"user_id": "user-1", "amount": 10}),
        ("create_refund", {"order_id": "ord-100", "reason": "damaged"}),
        ("create_refund", {"order_id": "ord-200", "reason": "wrong item"}),
        ("create_refund", {"order_id": "ord-300", "reason": "late complaint"}),
    ]
    for tool_name, arguments in calls:
        result = environment.call(tool_name, arguments, episode_id)
        route = environment.route_log[-1]["decision"]
        changed = result.state_before != result.state_after
        print(json.dumps({"call": {"tool": tool_name, "arguments": arguments}, "route": route, "ok": result.ok, "data": result.data, "error": result.error, "state_changed": changed, "provenance": result.provenance}, ensure_ascii=False))
    print("METRICS " + json.dumps(environment.metrics(), ensure_ascii=False, sort_keys=True))
    print(f"Calibration log: {output}")


if __name__ == "__main__":
    main()

