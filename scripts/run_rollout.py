#!/usr/bin/env python3
"""Run a short scripted rollout and print JSON results."""

import json

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.common.models import ToolCall
from hybrid_mcp_rl.training.rollout import run_scripted_rollout

with HybridEnvironment() as env:
    env.reset("script-rollout")
    calls = [ToolCall("get_order", {"order_id": "ord-100"}, "script-rollout"), ToolCall("create_refund", {"order_id": "ord-100", "reason": "damaged"}, "script-rollout")]
    print(json.dumps(run_scripted_rollout(env, calls), indent=2))

