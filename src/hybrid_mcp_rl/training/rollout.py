"""Backward-compatible scripted tool-call helper."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from hybrid_mcp_rl.common.models import ToolCall
from hybrid_mcp_rl.service import HybridEnvironment


def run_scripted_rollout(environment: HybridEnvironment, calls: Iterable[ToolCall]) -> list[dict[str, Any]]:
    return [environment.step(call).to_dict() for call in calls]

