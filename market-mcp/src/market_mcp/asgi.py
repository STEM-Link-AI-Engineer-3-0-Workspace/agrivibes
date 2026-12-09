"""HTTP entry point for the Market MCP service."""

from market_mcp.server import create_server

app = create_server().http_app(stateless_http=True, json_response=True)
