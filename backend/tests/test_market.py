"""Case 1: the Market specialist. A price can only come from a market tool reply."""

import asyncio

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from langchain_core.messages import AIMessage

from agrivibe.agents.market import MarketSpecialist
from agrivibe.core.mcp import load_market
from tests.fakes import ScriptedChatModel, load_fake_market

NADU_LAST_WEEK = {"variety": "Nadu", "week": "2026-W49", "price": 118, "unit": "LKR per kg"}
ASK_PRICE = AIMessage(
    content="",
    tool_calls=[{"name": "get_market_price", "args": {"variety": "Nadu", "week": "previous"}, "id": "c1"}],
)


def fake_market(down: bool = False) -> FastMCP:
    """A stand-in for market-mcp: one tool, a fixed price, or an error when the source is down."""
    mcp = FastMCP("market (test)", instructions="For 'last week' use week='previous'.")

    @mcp.tool
    def get_market_price(variety: str, week: str = "latest") -> dict:
        """The farm-gate price of one paddy variety in one week."""
        if down:
            raise ToolError("The price source is unavailable.")
        return NADU_LAST_WEEK

    return mcp


def test_price_comes_from_the_tool_reply():
    model = ScriptedChatModel(replies=[ASK_PRICE, AIMessage(content="Nadu: 118 LKR per kg in 2026-W49 (made up).")])
    specialist = MarketSpecialist(model, "unused", asyncio.run(load_market(fake_market())))

    finding = asyncio.run(specialist.ask("Price of Nadu last week?"))

    assert finding["data"] == {"replies": [NADU_LAST_WEEK]}
    assert "118" in finding["summary"]


def test_failed_tool_gives_no_price_even_if_the_model_invents_one():
    # The model "answers" 999 after the tool failed. The specialist must not pass it on.
    model = ScriptedChatModel(replies=[ASK_PRICE, AIMessage(content="Nadu is 999 LKR per kg.")])
    specialist = MarketSpecialist(model, "unused", asyncio.run(load_market(fake_market(down=True))))

    finding = asyncio.run(specialist.ask("Price of Nadu last week?"))

    assert finding["data"] == {}
    assert "unavailable" in finding["summary"]
    assert "999" not in finding["summary"]


def test_server_off_gives_unavailable_without_calling_the_model():
    model = ScriptedChatModel(replies=[])  # any model call would fail: there are no replies
    specialist = MarketSpecialist(model, "http://127.0.0.1:9/mcp", market=None)  # nothing listens on port 9

    finding = asyncio.run(specialist.ask("Price of Nadu?"))

    assert finding["data"] == {}
    assert "cannot be reached" in finding["summary"]
    assert model.calls == 0


def test_server_back_later_builds_the_agent():
    model = ScriptedChatModel(replies=[ASK_PRICE, AIMessage(content="Nadu: 118 LKR per kg in 2026-W49.")])
    specialist = MarketSpecialist(model, fake_market(), market=None)  # down at startup, reachable now

    finding = asyncio.run(specialist.ask("Price of Nadu last week?"))

    assert finding["data"] == {"replies": [NADU_LAST_WEEK]}

def test_unknown_variety_passes_on_the_servers_reason_but_no_price():
    # The server's error names the varieties it has. The model's invented 130 must still not get through.
    ask = AIMessage(content="", tool_calls=[{"name": "get_market_price", "args": {"variety": "Basmati"}, "id": "c1"}])
    model = ScriptedChatModel(replies=[ask, AIMessage(content="Basmati is about 130 LKR per kg.")])
    specialist = MarketSpecialist(model, "unused", asyncio.run(load_fake_market()))

    finding = asyncio.run(specialist.ask("Basmati price this week?"))

    assert finding["data"] == {}
    assert "unavailable" in finding["summary"]
    assert "Nadu, Samba" in finding["summary"]
    assert "130" not in finding["summary"]
