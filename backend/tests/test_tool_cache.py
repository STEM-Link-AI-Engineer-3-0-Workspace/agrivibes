"""FieldSat replies are reused for a while, failures never are, and one field's data never answers another's."""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from agrivibe.agents.fieldsat import FieldContext
from agrivibe.config import Settings
from agrivibe.core.cache import ToolCache
from agrivibe.core.guardrails import ToolErrorCounter, ToolOutputFence, specialist_guardrails
from tests.test_chat import MINNERIYA, REQUIREMENTS, calls, chat, use_orchestrator

POOR = "SL-PADDY-POOR"
WEATHER_FAIL = "SL-PADDY-WEATHER-FAIL"


class Clock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def request(field=MINNERIYA, name="get_weather_context", call_id="call-1", **args):
    """The part of a tool request the cache reads: the call, and the runtime context."""
    return SimpleNamespace(
        tool_call={"name": name, "args": {"field_id": "model-wrote-this", **args}, "id": call_id},
        runtime=SimpleNamespace(context=FieldContext(field_id=field)),
    )


def handler(counter, status="success"):
    """A stand-in for the real tool call. It counts how often it is asked."""

    async def run(req):
        counter.append(req.tool_call["id"])
        return ToolMessage(
            "ok", tool_call_id=req.tool_call["id"], name=req.tool_call["name"], status=status,
            artifact={"structured_content": {"rain": len(counter)}},
        )

    return run


# The cache on its own. The repo's tests are plain functions, so each one runs its coroutine with asyncio.run.


def call(cache, req, run):
    """Sends one tool request through the cache and waits for the reply."""
    return asyncio.run(cache.awrap_tool_call(req, run))


def test_the_second_identical_call_is_served_from_the_cache():
    cache, asked = ToolCache(60), []

    first = call(cache, request(call_id="a"), handler(asked))
    second = call(cache, request(call_id="b"), handler(asked))

    assert len(asked) == 1
    assert second.artifact == first.artifact
    assert second.tool_call_id == "b"  # the model matches a reply to its call by id


def test_a_different_field_is_not_served_from_the_cache():
    cache, asked = ToolCache(60), []

    call(cache, request(field=MINNERIYA), handler(asked))
    call(cache, request(field=POOR), handler(asked))

    assert len(asked) == 2


def test_a_different_tool_or_input_is_not_served_from_the_cache():
    cache, asked = ToolCache(60), []

    call(cache, request(name="get_satellite_analysis", comparison_days=14), handler(asked))
    call(cache, request(name="get_satellite_analysis", comparison_days=7), handler(asked))
    call(cache, request(name="get_weather_context"), handler(asked))

    assert len(asked) == 3


def test_the_key_uses_the_field_the_call_ran_on_not_the_one_the_model_wrote():
    cache, asked = ToolCache(60), []

    # The model writes a different field_id each time. The context says both calls are about Minneriya.
    one, two = request(), request()
    one.tool_call["args"]["field_id"] = "SL-PADDY-WRONG"
    two.tool_call["args"]["field_id"] = POOR
    call(cache, one, handler(asked))
    call(cache, two, handler(asked))

    assert len(asked) == 1


def test_a_reply_expires_after_the_lifetime():
    clock = Clock()
    cache, asked = ToolCache(60, clock=clock), []

    call(cache, request(), handler(asked))
    clock.now += 59
    call(cache, request(), handler(asked))
    clock.now += 2  # 61 seconds since it was stored
    call(cache, request(), handler(asked))

    assert len(asked) == 2


def test_a_failed_call_is_never_cached():
    cache, asked = ToolCache(60), []

    call(cache, request(), handler(asked, status="error"))
    call(cache, request(), handler(asked, status="error"))

    assert len(asked) == 2
    assert len(cache) == 0


def test_a_call_that_raises_is_not_cached_and_the_error_passes_through():
    cache, asked = ToolCache(60), []

    async def broken(req):
        asked.append(1)
        raise ConnectionError("FieldSat is down")

    for _ in range(2):
        with pytest.raises(ConnectionError):
            call(cache, request(), broken)

    assert len(asked) == 2
    assert len(cache) == 0


def test_a_failure_does_not_replace_a_good_reply_that_is_still_fresh():
    cache, asked = ToolCache(60), []

    call(cache, request(), handler(asked))
    again = call(cache, request(), handler(asked, status="error"))

    assert len(asked) == 1
    assert again.status == "success"


def test_a_lifetime_of_zero_switches_the_cache_off():
    cache, asked = ToolCache(0), []

    call(cache, request(), handler(asked))
    call(cache, request(), handler(asked))

    assert len(asked) == 2
    assert len(cache) == 0


def test_a_cached_reply_is_a_copy():
    cache, asked = ToolCache(60), []

    call(cache, request(), handler(asked))
    served = call(cache, request(call_id="b"), handler(asked))
    served.artifact["structured_content"]["rain"] = 999  # a caller changes what it was given
    again = call(cache, request(call_id="c"), handler(asked))

    assert again.artifact["structured_content"]["rain"] == 1


def test_a_full_cache_drops_the_oldest_reply():
    cache, asked = ToolCache(60, max_entries=2), []

    for field in ("A", "B", "C"):
        call(cache, request(field=field), handler(asked))
    assert len(cache) == 2

    call(cache, request(field="B"), handler(asked))  # still cached
    call(cache, request(field="A"), handler(asked))  # was dropped, so asked again
    assert len(asked) == 4


# The cache in the agent team: the fake FieldSat counts the calls it really receives.


def weather_turn(field=MINNERIYA, save=False):
    """One farmer message: the orchestrator asks Weather, which calls the weather tool once."""
    steps = [calls(("save_requirements", {**REQUIREMENTS, "field_id": field}))] if save else []
    return steps + [calls(("ask_weather_agent", {"task": "Rain last week"})), AIMessage(content="Done.")]


WEATHER_RUN = [calls(("get_weather_context", {"field_id": MINNERIYA})), AIMessage(content="46 mm expected.")]


def test_the_same_weather_question_twice_asks_fieldsat_once(client, vector_store):
    fieldsat = []
    use_orchestrator(
        vector_store, cache=ToolCache(60), fieldsat_calls=fieldsat,
        orchestrator=weather_turn(save=True) + weather_turn(),
        weather=WEATHER_RUN + WEATHER_RUN,
    )

    first = chat(client, "Has it rained on my Minneriya field?")
    second = chat(client, "And now?", thread_id=first["thread_id"])

    assert fieldsat == [("get_weather_context", MINNERIYA)]
    # The second answer has the same data as the first, and the response says where it came from.
    assert second["findings"]["weather"]["data"] == first["findings"]["weather"]["data"]
    assert "tool_cache_hit" not in first["guardrails"]
    assert "tool_cache_hit" in second["guardrails"]


def test_a_weather_question_for_a_different_field_is_not_served_from_the_cache(client, vector_store):
    fieldsat = []
    use_orchestrator(
        vector_store, cache=ToolCache(60), fieldsat_calls=fieldsat,
        orchestrator=weather_turn(save=True) + weather_turn(field=POOR, save=True),
        weather=WEATHER_RUN + WEATHER_RUN,  # the model writes Minneriya both times; the context decides
    )

    first = chat(client, "Has it rained on my Minneriya field?")
    chat(client, "And on my other field, the poor one?", thread_id=first["thread_id"])

    assert fieldsat == [("get_weather_context", MINNERIYA), ("get_weather_context", POOR)]


def test_a_failed_weather_call_is_asked_again_the_next_time(client, vector_store):
    fieldsat = []
    failing = [calls(("get_weather_context", {"field_id": WEATHER_FAIL})), AIMessage(content="No weather.")]
    use_orchestrator(
        vector_store, cache=ToolCache(60), fieldsat_calls=fieldsat,
        orchestrator=weather_turn(field=WEATHER_FAIL, save=True) + weather_turn(),
        weather=failing + failing,
    )

    first = chat(client, "Has it rained on my field?")
    second = chat(client, "Try again.", thread_id=first["thread_id"])

    assert fieldsat == [("get_weather_context", WEATHER_FAIL)] * 2
    assert first["missing"] == second["missing"] == ["weather"]
    assert "tool_cache_hit" not in second["guardrails"]


def test_satellite_replies_are_cached_per_input(client, vector_store):
    fieldsat = []

    def satellite(days):
        return [calls(("get_satellite_analysis", {"field_id": MINNERIYA, "comparison_days": days})),
                AIMessage(content="NDVI fell.")]

    def farm_turn():
        return [calls(("ask_farm_context_agent", {"task": "NDVI trend"})), AIMessage(content="Done.")]

    use_orchestrator(
        vector_store, cache=ToolCache(60), fieldsat_calls=fieldsat,
        orchestrator=[calls(("save_requirements", REQUIREMENTS)), *farm_turn(), *farm_turn(), *farm_turn()],
        farm_context=satellite(14) + satellite(14) + satellite(7),
    )

    first = chat(client, "How is my field?")
    chat(client, "And again?", thread_id=first["thread_id"])
    chat(client, "Over a week?", thread_id=first["thread_id"])

    # 14 days twice: one call. 7 days: a different input, so a second call.
    assert fieldsat == [("get_satellite_analysis", MINNERIYA)] * 2


def test_without_a_cache_every_question_asks_fieldsat(client, vector_store):
    fieldsat = []
    use_orchestrator(
        vector_store, fieldsat_calls=fieldsat,
        orchestrator=weather_turn(save=True) + weather_turn(),
        weather=WEATHER_RUN + WEATHER_RUN,
    )

    first = chat(client, "Has it rained on my Minneriya field?")
    chat(client, "And now?", thread_id=first["thread_id"])

    assert len(fieldsat) == 2


# Settings and wiring


def test_the_default_cache_lifetime_is_five_minutes(monkeypatch):
    monkeypatch.delenv("TOOL_CACHE_TTL_S", raising=False)
    assert Settings(_env_file=None).tool_cache_ttl_s == 300


@pytest.mark.parametrize("value", ["-1", "3601", "abc", "1.5"])
def test_an_invalid_cache_lifetime_is_refused_with_a_clear_error(monkeypatch, value):
    monkeypatch.setenv("TOOL_CACHE_TTL_S", value)
    with pytest.raises(ValidationError, match="tool_cache_ttl_s"):
        Settings(_env_file=None)


def test_a_cache_lifetime_of_zero_is_allowed(monkeypatch):
    monkeypatch.setenv("TOOL_CACHE_TTL_S", "0")
    assert Settings(_env_file=None).tool_cache_ttl_s == 0


def test_the_cache_is_the_outermost_guardrail():
    cache = ToolCache(60)

    guards = specialist_guardrails(Settings(_env_file=None), cache)

    assert guards[0] is cache
    assert [type(g) for g in guards[1:]] == [ToolOutputFence, ToolErrorCounter]


def test_the_cache_still_works_with_the_guardrails_off():
    cache = ToolCache(60)

    guards = specialist_guardrails(Settings(_env_file=None, guardrails=False), cache)

    assert guards == [cache, guards[1]]
    assert isinstance(guards[1], ToolErrorCounter)


def test_no_cache_means_the_guardrails_are_exactly_as_before():
    guards = specialist_guardrails(Settings(_env_file=None))

    assert [type(g) for g in guards] == [ToolOutputFence, ToolErrorCounter]