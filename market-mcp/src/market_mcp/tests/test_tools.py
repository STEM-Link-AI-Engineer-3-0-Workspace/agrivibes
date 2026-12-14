"""The market tools, called over MCP in memory: no port, no network."""

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from market_mcp.prices import PriceBook
from market_mcp.server import create_server


@pytest.fixture
def server():
    return create_server(PriceBook.load())


async def test_lists_two_tools(server):
    async with Client(server) as client:
        names = {tool.name for tool in await client.list_tools()}
    assert names == {"get_market_price", "get_guaranteed_price"}


async def test_previous_week_price(server):
    async with Client(server) as client:
        result = await client.call_tool("get_market_price", {"variety": "nadu", "week": "previous"})
    assert result.structured_content["week"] == "2026-W49"
    assert result.structured_content["price"] == 118
    assert result.structured_content["unit"] == "LKR per kg"
    assert "MADE-UP" in result.structured_content["note"]


async def test_guaranteed_price(server):
    async with Client(server) as client:
        result = await client.call_tool("get_guaranteed_price", {"variety": "Samba"})
    assert result.structured_content["guaranteed_price"] == 125


async def test_unknown_variety_is_an_error_not_a_number(server):
    async with Client(server) as client:
        with pytest.raises(ToolError, match="Known varieties: Nadu, Samba"):
            await client.call_tool("get_market_price", {"variety": "Basmati"})