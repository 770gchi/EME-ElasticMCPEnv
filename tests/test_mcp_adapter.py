import pytest

pytest.importorskip("mcp")

from hybrid_mcp_rl import HybridEnvironment
from hybrid_mcp_rl.mcp_server.server import create_server


def test_fastmcp_server_can_be_constructed():
    assert create_server(HybridEnvironment()) is not None

