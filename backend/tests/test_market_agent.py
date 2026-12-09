import asyncio
from datetime import UTC, datetime

import pytest
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from langchain_core.messages import AIMessage

from agrivibe import dependencies
from agrivibe.agents.market import agent as market_agent
from agrivibe.config import Settings
from agrivibe.core.mcp import load_market_tools
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

MARKET_PRICE = {
    "variety": "Nadu", "week_start": "2026-11-30", "market_price": 124,
    "currency": "LKR", "unit": "kg", "is_synthetic": True,
}
GUARANTEED_PRICE = {
    "variety": "Nadu", "guaranteed_price": 110, "currency": "LKR", "unit": "kg", "is_synthetic": True,
}
MISSING_WEEK = {"status": "unavailable", "reason": "No market price for that variety and week."}


def fake_market(requests=None):
    server = FastMCP("Test Market")

    @server.tool
    def get_market_price(variety: str, week_start: str) -> dict:
        if requests is not None:
            requests.append(("market", variety, week_start))
        if variety == "offline":
            raise ToolError("Market service failed.")
        if week_start != MARKET_PRICE["week_start"]:
            return MISSING_WEEK
        return MARKET_PRICE

    @server.tool
    def get_guaranteed_price(variety: str) -> dict:
        if requests is not None:
            requests.append(("guaranteed", variety))
        return GUARANTEED_PRICE

    return server


def call(tool_name, **args):
    return AIMessage(content="", tool_calls=[{"name": tool_name, "args": args, "id": tool_name}])


async def run_chat(monkeypatch, replies, server, message="Check the market."):
    model = ScriptedChatModel(replies=replies)
    monkeypatch.setattr(dependencies, "create_chat_model", lambda settings: model)
    monkeypatch.setattr(dependencies, "get_vector_store", FakeVectorStore)
    monkeypatch.setattr(dependencies, "get_reranker", lambda: None)
    monkeypatch.setattr(dependencies, "get_observability", lambda: None)
    settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key", moderation=False)
    service = dependencies.build_chat_service(
        settings, await load_fake_fieldsat(), market_tools=await load_market_tools(server)
    )
    return await service.chat(message, user_id="farmer-market-test"), model


def test_market_prices_reach_advisory_as_grounded_synthetic_findings(monkeypatch):
    reply, model = asyncio.run(run_chat(monkeypatch, [
        call("ask_market_agent", task="Find both Nadu prices for the week starting 2026-11-30."),
        call("get_market_price", variety="Nadu", week_start="2026-11-30"),
        call("get_guaranteed_price", variety="Nadu"),
        AIMessage(content="The market price is 999 per bag."),
        call("ask_advisory_agent", decision="Consider the two prices."),
        AIMessage(content="The market evidence is synthetic demo data."),
    ], fake_market()))

    assert reply.tools_called == ["ask_market_agent", "ask_advisory_agent"]
    assert reply.requirements is None
    finding = reply.findings["market"]
    assert finding.data == {"lookups": [MARKET_PRICE, GUARANTEED_PRICE]}
    assert finding.summary == (
        "Market price for Nadu for the week starting 2026-11-30: 124 LKR/kg (synthetic demo data). "
        "Guaranteed price for Nadu: 110 LKR/kg (synthetic demo data)."
    )
    advisory_message = model.received[-1][-1].text
    assert finding.summary in advisory_message
    assert "999" not in advisory_message


@pytest.mark.parametrize(
    ("variety", "week_start", "expected_data"),
    [
        ("Nadu", "2026-11-23", {"lookups": [MISSING_WEEK]}),
        ("offline", "2026-11-30", {}),
    ],
)
def test_unavailable_and_failed_lookups_preserve_only_tool_evidence(monkeypatch, variety, week_start, expected_data):
    reply, _ = asyncio.run(run_chat(monkeypatch, [
        call("ask_market_agent", task="Find the requested market price."),
        call("get_market_price", variety=variety, week_start=week_start),
        AIMessage(content="Use 999 instead."),
        AIMessage(content="Market price information is unavailable."),
    ], fake_market()))

    finding = reply.findings["market"]
    assert finding.data == expected_data
    expected_summary = "Market price information is unavailable."
    if expected_data:
        expected_summary += f" {MISSING_WEEK['reason']}"
    assert finding.summary == expected_summary


def test_no_market_tools_still_produces_an_unavailable_finding(monkeypatch):
    reply, model = asyncio.run(run_chat(monkeypatch, [
        call("ask_market_agent", task="Find the guaranteed price for Nadu."),
        AIMessage(content="Market price information is unavailable."),
    ], None))

    assert reply.tools_called == ["ask_market_agent"]
    assert model.calls == 2
    assert reply.findings["market"].model_dump() == {
        "summary": "Market price information is unavailable.", "data": {},
    }


@pytest.mark.parametrize(
    ("instant", "expected_monday", "expected_lookup"),
    [
        (datetime(2026, 12, 10, 12, tzinfo=UTC), "2026-11-30", MARKET_PRICE),
        # Still Sunday in UTC, already Monday in Colombo.
        (datetime(2026, 12, 6, 19, tzinfo=UTC), "2026-11-30", MARKET_PRICE),
        (datetime(2026, 12, 3, 12, tzinfo=UTC), "2026-11-23", MISSING_WEEK),
    ],
)
def test_last_week_price_calls_market_only(monkeypatch, instant, expected_monday, expected_lookup):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)

    monkeypatch.setattr(market_agent, "datetime", FixedDateTime)
    requests = []
    reply, model = asyncio.run(run_chat(monkeypatch, [
        call("ask_market_agent", task="Find the market price for Nadu last week."),
        call("get_market_price", variety="Nadu", week_start="last week"),
        AIMessage(content="Lookup complete."),
        AIMessage(content="See the Market finding."),
    ], fake_market(requests), message="What was the price of Nadu rice last week?"))

    assert reply.tools_called == ["ask_market_agent"]
    assert reply.requirements is None
    assert requests == [("market", "Nadu", expected_monday)]
    assert reply.findings["market"].data == {"lookups": [expected_lookup]}
    assert "No field is needed" in model.received[0][0].text
    if expected_lookup == MISSING_WEEK:
        assert "unavailable" in reply.findings["market"].summary


def test_guaranteed_price_calls_market_only(monkeypatch):
    requests = []
    reply, _ = asyncio.run(run_chat(monkeypatch, [
        call("ask_market_agent", task="Look up the guaranteed price for Nadu."),
        call("get_guaranteed_price", variety="Nadu"),
        AIMessage(content="Lookup complete."),
        AIMessage(content="The synthetic demo guaranteed price is 110 LKR/kg."),
    ], fake_market(requests), message="What is the guaranteed price for Nadu rice?"))

    assert reply.tools_called == ["ask_market_agent"]
    assert reply.requirements is None
    assert set(reply.findings) == {"market"}
    assert requests == [("guaranteed", "Nadu")]


def test_sell_or_wait_runs_advisory_after_market_and_weather_without_guessing_variety(monkeypatch):
    field = "SL-PADDY-MINNERIYA"
    requests = []
    reply, model = asyncio.run(run_chat(monkeypatch, [
        call("save_requirements", field_id=field, crop="paddy", problem="sell or wait", timeframe="two weeks"),
        AIMessage(content="", tool_calls=[
            {"name": "ask_market_agent", "args": {"task": "Check market evidence.", "variety_known": False}, "id": "market"},
            {"name": "ask_weather_agent", "args": {"task": "Check rain for harvest timing."}, "id": "weather"},
        ]),
        call("get_weather_context", field_id=field),
        AIMessage(content="46 mm of rain expected in 48 hours."),
        call("ask_advisory_agent", decision="Sell the harvest now or wait two weeks?"),
        AIMessage(content="Check transport timing because rain is expected (weather). Confirm your variety and "
                  "the current offer before deciding, since price information is unavailable (market)."),
    ], fake_market(requests), message="Should I sell my harvest now or wait two weeks? My field is Minneriya."))

    assert reply.tools_called == ["save_requirements", "ask_market_agent", "ask_weather_agent", "ask_advisory_agent"]
    assert requests == []
    assert set(reply.findings) == {"market", "weather"}
    assert reply.findings["market"].data == {}
    assert "The rice variety is unknown." in reply.findings["market"].summary
    advisory_prompt, advisory_task = [message.text for message in model.received[-1]]
    assert "Do not infer a rice variety or predict a future price" in advisory_prompt
    assert reply.findings["market"].summary in advisory_task
    assert reply.findings["weather"].summary in advisory_task
    assert '"rainfall_forecast_next_48_hours_mm": 46.0' in advisory_task


def test_top_dressing_keeps_knowledge_only_route(monkeypatch):
    requests = []
    question = "When is the first top dressing due on the Minneriya field?"
    reply, _ = asyncio.run(run_chat(monkeypatch, [
        call("ask_knowledge_agent", question=question),
        call("CitedAnswer", found=False, sentences=[]),
        AIMessage(content="The knowledge base does not cover this."),
    ], fake_market(requests), message=question))

    assert reply.tools_called == ["ask_knowledge_agent"]
    assert set(reply.findings) == {"knowledge"}
    assert requests == []
