import asyncio
import time

import pytest
from pydantic import ValidationError

from agrivibe.agents.orchestrator.memory import Finding
from agrivibe.agents.orchestrator.tools import make_specialist_tools, timed_out
from agrivibe.config import Settings
from agrivibe.core.tool_cache import ReadOnlyToolCache
from agrivibe.models.chat import ChatResponse
from agrivibe.service.chatting import _extract_missing


def test_settings_validation_rejects_invalid_values():
    with pytest.raises(ValidationError):
        Settings(
            openai_api_key="sk-test",
            pinecone_api_key="pc-test",
            specialist_timeout_s=0,
        )

    with pytest.raises(ValidationError):
        Settings(
            openai_api_key="sk-test",
            pinecone_api_key="pc-test",
            search_k=6,
            rerank_candidates=4,
        )

    cfg = Settings(
        openai_api_key="sk-test",
        pinecone_api_key="pc-test",
        specialist_timeout_s=2.5,
        tool_cache_ttl_s=30.0,
    )
    assert cfg.specialist_timeout_s == 2.5
    assert cfg.tool_cache_ttl_s == 30.0


def test_read_only_cache_hits_and_never_caches_failures():
    async def _run():
        cache = ReadOnlyToolCache(ttl_s=60.0)
        calls = 0

        async def flaky_runner() -> Finding:
            nonlocal calls
            calls += 1
            if calls == 1:
                return Finding(summary="This agent failed and returned nothing (boom).", data={})
            return Finding(summary="Rain 12mm.", data={"rainfall_last_7_days_mm": 12.0})

        def is_failure(f: Finding) -> bool:
            return not f.get("data") or bool((f.get("data") or {}).get("error"))

        first = await cache.get_or_run("weather:key1", flaky_runner, is_failure=is_failure)
        assert calls == 1
        assert first["data"] == {}

        second = await cache.get_or_run("weather:key1", flaky_runner, is_failure=is_failure)
        assert calls == 2
        assert second["data"]["rainfall_last_7_days_mm"] == 12.0

        third = await cache.get_or_run("weather:key1", flaky_runner, is_failure=is_failure)
        assert calls == 2
        assert third == second

    asyncio.run(_run())


def test_specialist_timeout_produces_fallback_and_missing_list():
    class SlowAgent:
        name = "weather_agent"

        async def ainvoke(self, *_args, **_kwargs):
            await asyncio.sleep(0.25)
            return {"structured_response": None}

    class DummyAgent:
        name = "dummy_agent"

        async def ainvoke(self, *_args, **_kwargs):
            return {"messages": []}

    settings = Settings(
        openai_api_key="sk-test",
        pinecone_api_key="pc-test",
        specialist_timeout_s=0.05,
        tool_cache_ttl_s=60.0,
    )
    tools = make_specialist_tools(
        SlowAgent(),
        DummyAgent(),
        DummyAgent(),
        DummyAgent(),
        settings=settings,
        cache=ReadOnlyToolCache(ttl_s=60.0),
    )
    ask_weather = next(t for t in tools if t.name == "ask_weather_agent")

    requirements = {"field_id": "SL-PADDY-SLOW", "crop": "paddy", "problem": "rain", "timeframe": "now"}

    class FakeRuntime:
        def __init__(self):
            self.tool_call_id = "call-1"
            self.state = {"requirements": requirements}
            self.store = None
            self.context = None
            self.config = {}

    async def _run():
        start = time.monotonic()
        cmd = await ask_weather.coroutine(task="Check rain", runtime=FakeRuntime())
        elapsed = time.monotonic() - start
        assert elapsed < 0.22

        weather_finding = cmd.update["findings"]["weather"]
        assert weather_finding["data"].get("error") == "timeout"
        assert weather_finding["summary"] == timed_out("weather", 0.05)["summary"]

        missing = _extract_missing([], cmd.update["findings"])
        assert "weather" in missing

        resp = ChatResponse(
            message="Check rain",
            user_id="farmer-001",
            thread_id="thread-1",
            answer="Partial answer using available data.",
            tools_called=["ask_weather_agent"],
            requirements=requirements,
            findings=cmd.update["findings"],
            missing=missing,
        )
        assert resp.missing == ["weather"]

    asyncio.run(_run())
