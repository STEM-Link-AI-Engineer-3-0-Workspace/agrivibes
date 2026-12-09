import pytest
from fastmcp import Client

from market_mcp.server import create_server


async def test_market_price_and_tool_descriptions(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    async with Client(create_server()) as client:
        tools = await client.list_tools()
        result = await client.call_tool(
            "get_market_price", {"variety": " nAdU ", "week_start": "2026-11-30"}
        )

    assert {tool.name for tool in tools} == {"get_market_price", "get_guaranteed_price"}
    assert all("synthetic demo data" in tool.description for tool in tools)
    assert result.structured_content == {
        "variety": "Nadu",
        "week_start": "2026-11-30",
        "market_price": 124,
        "currency": "LKR",
        "unit": "kg",
        "is_synthetic": True,
    }


async def test_guaranteed_price():
    async with Client(create_server()) as client:
        result = await client.call_tool("get_guaranteed_price", {"variety": " nAdU "})

    assert result.structured_content == {
        "variety": "Nadu",
        "guaranteed_price": 110,
        "currency": "LKR",
        "unit": "kg",
        "is_synthetic": True,
    }


@pytest.mark.parametrize(
    ("variety", "week_start", "reason"),
    [
        ("Unknown", "2026-11-30", "Variety is not in the demo dataset."),
        ("Nadu", "2026-02-30", "week_start must be a Monday in YYYY-MM-DD format."),
        ("Nadu", "20261130", "week_start must be a Monday in YYYY-MM-DD format."),
        ("Nadu", "2026-12-01", "week_start must be a Monday in YYYY-MM-DD format."),
        ("Nadu", "2026-10-26", "No market price for that variety and week."),
    ],
)
async def test_market_price_unavailable(variety, week_start, reason):
    async with Client(create_server()) as client:
        result = await client.call_tool(
            "get_market_price", {"variety": variety, "week_start": week_start}
        )

    assert result.structured_content == {"status": "unavailable", "reason": reason}


async def test_guaranteed_price_unavailable():
    async with Client(create_server()) as client:
        result = await client.call_tool("get_guaranteed_price", {"variety": "Unknown"})

    assert result.structured_content == {
        "status": "unavailable",
        "reason": "Variety is not in the demo dataset.",
    }
