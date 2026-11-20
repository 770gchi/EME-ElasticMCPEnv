#!/usr/bin/env python3
"""Exercise a known policy conflict and report simulator/reference gap."""

import json

from hybrid_mcp_rl import HybridEnvironment

with HybridEnvironment() as env:
    env.reset("gap-eval")
    env.call("create_refund", {"order_id": "ord-300", "reason": "late complaint"}, "gap-eval")
    print(json.dumps({"metrics": env.metrics(), "calibration": env.calibration.records}, indent=2))

