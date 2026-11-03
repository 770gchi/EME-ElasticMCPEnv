"""Thin FastMCP adapter; all policy and state live in HybridEnvironment."""

from __future__ import annotations

import json
import os
from typing import Any

from hybrid_mcp_rl.service import HybridEnvironment


def create_server(environment: HybridEnvironment | None = None) -> Any:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:  # pragma: no cover - only hit without optional runtime install
        raise RuntimeError("Install the project with `pip install -e .` to run the MCP server") from exc

    env = environment or HybridEnvironment(
        database=os.environ.get("HYBRID_MCP_DATABASE", ":memory:"),
        calibration_path=os.environ.get("HYBRID_MCP_CALIBRATION", "work/mcp_calibration.jsonl"),
    )
    server = FastMCP("hybrid-ecommerce-environment")

    @server.resource("hybrid://capabilities")
    def capabilities() -> str:
        """Describe environment/executor schema versions, tools, preview support, and health."""
        return json.dumps(env.capabilities(), sort_keys=True)

    @server.tool()
    def get_order(order_id: str, episode_id: str = "default", call_id: str | None = None, expected_state_version: int | None = None) -> dict[str, Any]:
        """Return an order from episode-local state."""
        return env.call("get_order", {"order_id": order_id}, episode_id, call_id, expected_state_version).to_dict()

    @server.tool()
    def create_refund(order_id: str, reason: str, episode_id: str = "default", call_id: str | None = None, expected_state_version: int | None = None) -> dict[str, Any]:
        """Create a refund through the hybrid trust router."""
        return env.call("create_refund", {"order_id": order_id, "reason": reason}, episode_id, call_id, expected_state_version).to_dict()

    @server.tool()
    def change_address(order_id: str, new_address: str, episode_id: str = "default", call_id: str | None = None, expected_state_version: int | None = None) -> dict[str, Any]:
        """Change the address of an unshipped order."""
        return env.call("change_address", {"order_id": order_id, "new_address": new_address}, episode_id, call_id, expected_state_version).to_dict()

    @server.tool()
    def send_coupon(user_id: str, amount: float, episode_id: str = "default", call_id: str | None = None, expected_state_version: int | None = None) -> dict[str, Any]:
        """Credit a bounded coupon amount to a user."""
        return env.call("send_coupon", {"user_id": user_id, "amount": amount}, episode_id, call_id, expected_state_version).to_dict()

    return server


def main() -> None:
    create_server().run()


if __name__ == "__main__":
    main()

