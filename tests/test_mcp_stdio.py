import json
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from hybrid_mcp_rl.mcp_server.client import MCPToolTimeout, MCPTransportUnavailable, call_tool_with_timeout

ROOT = Path(__file__).resolve().parents[1]


@asynccontextmanager
async def hybrid_session(database: Path):
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "hybrid_mcp_rl.mcp_server.server"],
        cwd=ROOT,
        env={"HYBRID_MCP_DATABASE": str(database), "HYBRID_MCP_CALIBRATION": str(database.with_suffix(".jsonl"))},
    )
    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream, read_timeout_seconds=timedelta(seconds=5)) as session:
            await session.initialize()
            yield session


def test_real_stdio_transport_tools_capabilities_isolation_and_restart(tmp_path):
    database = tmp_path / "mcp.sqlite3"

    async def scenario():
        async with hybrid_session(database) as session:
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {"get_order", "create_refund", "change_address", "send_coupon"}
            change_schema = next(tool.inputSchema for tool in tools.tools if tool.name == "change_address")
            assert {"episode_id", "call_id", "expected_state_version"} <= set(change_schema["properties"])

            resources = await session.list_resources()
            assert {str(resource.uri) for resource in resources.resources} == {"hybrid://capabilities"}
            resource = await session.read_resource("hybrid://capabilities")
            capabilities = json.loads(resource.contents[0].text)
            assert capabilities["executors"]["sandbox"]["isolation"] == "reference"

            changed = (await session.call_tool("change_address", {"order_id": "ord-400", "new_address": "88 MCP Avenue", "episode_id": "stdio-a", "call_id": "address-1", "expected_state_version": 0})).structuredContent
            coupon = (await session.call_tool("send_coupon", {"user_id": "user-1", "amount": 5, "episode_id": "stdio-a", "call_id": "coupon-1", "expected_state_version": 1})).structuredContent
            retry = (await session.call_tool("send_coupon", {"user_id": "user-1", "amount": 5, "episode_id": "stdio-a", "call_id": "coupon-1", "expected_state_version": 1})).structuredContent
            refund = (await session.call_tool("create_refund", {"order_id": "ord-100", "reason": "stdio test", "episode_id": "stdio-a", "call_id": "refund-1", "expected_state_version": 2})).structuredContent
            denied = (await session.call_tool("change_address", {"order_id": "ord-100", "new_address": "99 Invalid Road", "episode_id": "stdio-a", "call_id": "address-denied", "expected_state_version": 3})).structuredContent
            isolated = (await session.call_tool("get_order", {"order_id": "ord-400", "episode_id": "stdio-b"})).structuredContent

            assert changed["ok"] and changed["state_version_after"] == 1
            assert coupon["ok"] and retry["idempotent_replay"]
            assert refund["ok"] and refund["executor_type"] == "simulator"
            assert not denied["ok"] and denied["error"]["code"] == "invalid_order_state"
            assert isolated["data"]["order"]["address"] == "4 Change Ave"

        # A new server process must observe the same persistent episode state.
        async with hybrid_session(database) as restarted:
            persisted = (await restarted.call_tool("get_order", {"order_id": "ord-400", "episode_id": "stdio-a"})).structuredContent
            assert persisted["data"]["order"]["address"] == "88 MCP Avenue"

    anyio.run(scenario)


def test_client_timeout_boundary_uses_real_stdio_transport():
    async def scenario():
        parameters = StdioServerParameters(command=sys.executable, args=[str(ROOT / "tests/fixtures/slow_mcp_server.py")], cwd=ROOT)
        timeout_seen = False
        try:
            async with stdio_client(parameters) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    with pytest.raises(MCPToolTimeout):
                        await call_tool_with_timeout(session, "slow", {"delay": 0.25}, timeout_seconds=0.02)
                    timeout_seen = True
        except* anyio.BrokenResourceError:
            # Cancelling an in-flight stdio request invalidates this SDK session;
            # callers must open a fresh transport before retrying.
            pass
        assert timeout_seen

    anyio.run(scenario)


def test_client_normalizes_broken_transport():
    class BrokenSession:
        async def call_tool(self, *args, **kwargs):
            raise anyio.BrokenResourceError

    async def scenario():
        with pytest.raises(MCPTransportUnavailable):
            await call_tool_with_timeout(BrokenSession(), "anything", {})

    anyio.run(scenario)

