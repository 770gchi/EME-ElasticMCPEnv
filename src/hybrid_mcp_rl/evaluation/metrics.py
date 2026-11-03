"""Evaluation helpers over route and calibration logs."""

from __future__ import annotations

from typing import Any

from hybrid_mcp_rl.service import HybridEnvironment


def summarize(environment: HybridEnvironment) -> dict[str, Any]:
    return environment.metrics()

