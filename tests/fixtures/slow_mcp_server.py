"""Test-only MCP server with a deliberately slow tool."""

from __future__ import annotations

import time

from mcp.server.fastmcp import FastMCP

server = FastMCP("slow-test-server")


@server.tool()
def slow(delay: float = 0.5) -> dict[str, float]:
    time.sleep(delay)
    return {"delay": delay}


if __name__ == "__main__":
    server.run()

