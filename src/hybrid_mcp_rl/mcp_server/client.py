"""Small client-side boundary that normalizes MCP timeout and transport failures."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import anyio
from mcp import ClientSession


class MCPClientBoundaryError(RuntimeError):
    """Base error for failures before a structured tool result is received."""


class MCPToolTimeout(MCPClientBoundaryError):
    pass


class MCPTransportUnavailable(MCPClientBoundaryError):
    pass


async def call_tool_with_timeout(
    session: ClientSession,
    name: str,
    arguments: dict[str, Any],
    *,
    timeout_seconds: float = 10.0,
) -> Any:
    try:
        with anyio.fail_after(timeout_seconds):
            return await session.call_tool(name, arguments, read_timeout_seconds=timedelta(seconds=timeout_seconds))
    except TimeoutError as exc:
        raise MCPToolTimeout(f"MCP tool {name} exceeded {timeout_seconds} seconds") from exc
    except (anyio.BrokenResourceError, anyio.ClosedResourceError, anyio.EndOfStream) as exc:
        raise MCPTransportUnavailable(f"MCP transport became unavailable while calling {name}") from exc
