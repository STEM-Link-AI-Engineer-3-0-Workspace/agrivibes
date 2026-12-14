"""A slow specialist must not hold up the answer, and a bad setting must stop the app at startup."""

import asyncio
import time

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from agrivibe.config import Settings
from tests.fakes import SLOW_SECONDS
from tests.test_chat import MINNERIYA, REQUIREMENTS, calls, chat, use_orchestrator

SLOW = "SL-PADDY-SLOW"
SLOW_REQUIREMENTS = {**REQUIREMENTS, "field_id": SLOW}
TIMEOUT_S = 0.3  # far below SLOW_SECONDS, so the slow specialist always runs out of time


def slow_weather_turn(timeout_s=TIMEOUT_S):
    """Weather is asked about the slow field; the orchestrator then answers without it."""
    return {
        "timeout_s": timeout_s,
        "orchestrator": [
            calls(("save_requirements", SLOW_REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain last week"})),
            AIMessage(content="I could not get the weather, so I cannot say."),
        ],
        "weather": [
            calls(("get_weather_context", {"field_id": SLOW})),
            AIMessage(content="Never reached."),
        ],
    }


def test_a_slow_specialist_times_out_and_the_chat_carries_on(client, vector_store):
    use_orchestrator(vector_store, **slow_weather_turn())

    started = time.monotonic()
    body = chat(client, "Has it rained on my slow field?")
    elapsed = time.monotonic() - started

    assert elapsed < SLOW_SECONDS  # it did not wait for the slow tool
    assert body["answer"] == "I could not get the weather, so I cannot say."
    weather = body["findings"]["weather"]
    assert weather["data"] == {}
    assert "did not answer within 0.3 seconds" in weather["summary"]


def test_a_timeout_is_recorded_as_a_guardrail_event(client, vector_store):
    use_orchestrator(vector_store, **slow_weather_turn())

    body = chat(client, "Has it rained on my slow field?")

    assert "specialist_timeout" in body["guardrails"]


def test_a_fast_specialist_is_not_affected_by_the_limit(client, vector_store):
    use_orchestrator(
        vector_store,
        timeout_s=5,
        orchestrator=[
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain last week"})),
            AIMessage(content="Heavy rain is coming."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": MINNERIYA})),
            AIMessage(content="46 mm of rain expected in 48 hours."),
        ],
    )

    body = chat(client, "Has it rained on my Minneriya field?")

    assert body["findings"]["weather"]["data"]["rainfall_last_7_days_mm"] == 112.0
    assert body["guardrails"] == []


def test_without_a_limit_a_slow_specialist_is_waited_for(client, vector_store):
    use_orchestrator(vector_store, **slow_weather_turn(timeout_s=None))

    body = chat(client, "Has it rained on my slow field?")

    assert body["findings"]["weather"]["summary"] == "Never reached."


def test_one_slow_specialist_does_not_stop_the_other(client, vector_store):
    use_orchestrator(
        vector_store,
        timeout_s=TIMEOUT_S,
        orchestrator=[
            calls(("save_requirements", SLOW_REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain"}), ("ask_farm_context_agent", {"task": "NDVI"})),
            AIMessage(content="Both are slow."),
        ],
        weather=[calls(("get_weather_context", {"field_id": SLOW})), AIMessage(content="x")],
        farm_context=[calls(("get_satellite_analysis", {"field_id": SLOW, "comparison_days": 14})), AIMessage(content="x")],
    )

    started = time.monotonic()
    body = chat(client, "How is my slow field?")

    # The two specialists run in parallel, so the wait is one limit, not two.
    assert time.monotonic() - started < SLOW_SECONDS
    assert body["findings"]["weather"]["data"] == {}
    assert body["findings"]["farm_context"]["data"] == {}


def stall_every_specialist(monkeypatch):
    """Makes the knowledge and advisory calls outlast any limit.

    Those two specialists run on a scripted model, which cannot wait. So the test swaps asyncio.wait_for, as the
    tools module sees it, for a version that throws away the real call and waits SLOW_SECONDS instead.
    """
    real_wait_for = asyncio.wait_for

    async def stalled(awaitable, timeout):
        awaitable.close()
        return await real_wait_for(asyncio.sleep(SLOW_SECONDS), timeout)

    monkeypatch.setattr("agrivibe.agents.orchestrator.tools.asyncio.wait_for", stalled)


def test_a_knowledge_timeout_is_reported_like_any_other(client, vector_store, monkeypatch):
    use_orchestrator(
        vector_store,
        timeout_s=TIMEOUT_S,
        orchestrator=[
            calls(("ask_knowledge_agent", {"question": "When is the first top dressing due?"})),
            AIMessage(content="The documents are not available right now."),
        ],
    )
    stall_every_specialist(monkeypatch)

    body = chat(client, "When is the first top dressing due?")

    assert body["findings"]["knowledge"]["data"] == {}
    assert "did not answer within 0.3 seconds" in body["findings"]["knowledge"]["summary"]
    assert "specialist_timeout" in body["guardrails"]


def test_an_advisory_timeout_tells_the_farmer_to_try_again(client, vector_store, monkeypatch):
    use_orchestrator(
        vector_store,
        timeout_s=TIMEOUT_S,
        orchestrator=[calls(("ask_advisory_agent", {"decision": "Should I spray this week?"}))],
    )
    stall_every_specialist(monkeypatch)

    body = chat(client, "Should I spray this week?")

    # The advisory answer goes straight to the farmer, so it is a plain sentence, not an error message.
    assert body["answer"] == "I could not put a recommendation together in time. Please try again later."
    assert "specialist_timeout" in body["guardrails"]


def test_the_default_timeout_is_thirty_seconds(monkeypatch):
    monkeypatch.delenv("SPECIALIST_TIMEOUT_S", raising=False)
    assert Settings(_env_file=None).specialist_timeout_s == 30


@pytest.mark.parametrize("value", ["0", "-5", "abc", "500"])
def test_an_invalid_timeout_is_refused_with_a_clear_error(monkeypatch, value):
    monkeypatch.setenv("SPECIALIST_TIMEOUT_S", value)
    with pytest.raises(ValidationError, match="specialist_timeout_s"):
        Settings(_env_file=None)


def test_the_timeout_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("SPECIALIST_TIMEOUT_S", "8")
    assert Settings(_env_file=None).specialist_timeout_s == 8