# MCP server

The FastMCP adapter exposes uniform tool schemas and a `hybrid://capabilities` resource while delegating all state and policy to `HybridEnvironment`. `client.py` normalizes tool timeout and broken-transport failures. `HYBRID_MCP_DATABASE` selects persistent SQLite state and `HYBRID_MCP_CALIBRATION` selects the calibration log.

