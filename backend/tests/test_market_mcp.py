import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from fastmcp import FastMCP

from agrivibe import main
from agrivibe.config import Settings
from agrivibe.core import mcp


@pytest.fixture
def startup(monkeypatch):
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        market_mcp_url="http://market-mcp:8002/mcp",
    )
    fieldsat = mcp.FieldSat(tools=[], instructions="")
    load_fieldsat = AsyncMock(return_value=fieldsat)
    build_chat_service = Mock()
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(main, "load_fieldsat", load_fieldsat)
    monkeypatch.setattr(main, "build_chat_service", build_chat_service)
    return settings, fieldsat, load_fieldsat, build_chat_service


def test_startup_discovers_required_market_tools(monkeypatch, startup):
    server = FastMCP("Test Market")
    for name in ("get_guaranteed_price", "extra_tool", "get_market_price"):
        server.tool(name=name)(lambda: {"is_synthetic": True})
    adapter_factory = Mock(return_value=mcp.MCPAdapter(server))
    monkeypatch.setattr(mcp, "MCPAdapter", adapter_factory)

    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert [tool.name for tool in main.app.state.market_tools] == [
            "get_market_price",
            "get_guaranteed_price",
        ]

    settings, fieldsat, load_fieldsat, build_chat_service = startup
    adapter_factory.assert_called_once_with(settings.market_mcp_url)
    load_fieldsat.assert_awaited_once_with(settings.fieldsat_url)
    build_chat_service.assert_called_once_with(settings, fieldsat, market_tools=main.app.state.market_tools)


def test_startup_continues_when_market_unreachable(monkeypatch, startup, caplog):
    adapter = AsyncMock()
    adapter.__aenter__.side_effect = ConnectionError("Connection refused")
    monkeypatch.setattr(mcp, "MCPAdapter", Mock(return_value=adapter))
    settings, fieldsat, _, build_chat_service = startup

    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert main.app.state.market_tools == []
        assert main.app.state.chat_service is build_chat_service.return_value

    build_chat_service.assert_called_once_with(settings, fieldsat, market_tools=[])
    assert "Market MCP discovery failed (ConnectionError)" in caplog.text


def test_startup_skips_market_discovery_when_url_is_unset(monkeypatch, startup):
    settings, _, _, _ = startup
    settings.market_mcp_url = None
    adapter_factory = Mock()
    monkeypatch.setattr(mcp, "MCPAdapter", adapter_factory)

    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert main.app.state.market_tools == []

    adapter_factory.assert_not_called()


def test_discovery_rejects_an_incomplete_tool_set(caplog):
    server = FastMCP("Incomplete Market")
    server.tool(name="get_market_price")(lambda: {"is_synthetic": True})

    assert asyncio.run(mcp.load_market_tools(server)) == []
    assert "Market MCP is missing required tools: get_guaranteed_price" in caplog.text


def test_discovery_times_out(monkeypatch, caplog):
    async def wait_for_tools():
        await asyncio.Event().wait()

    adapter = AsyncMock()
    adapter.__aenter__.return_value.list_tools = AsyncMock(side_effect=wait_for_tools)
    monkeypatch.setattr(mcp, "MCPAdapter", Mock(return_value=adapter))
    monkeypatch.setattr(mcp, "MARKET_DISCOVERY_TIMEOUT_S", 0.01)

    assert asyncio.run(mcp.load_market_tools("http://market-mcp:8002/mcp")) == []
    assert "Market MCP discovery timed out" in caplog.text
