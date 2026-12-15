"""Unit tests for Phase 2.2: async store calls, optional database_url, and build_chat_service DI."""

import asyncio
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe import dependencies
from agrivibe.agents.orchestrator.fact_extraction import (
    ExtractedFactCandidate,
    ExtractedFarmerFacts,
    FarmerFactExtractionMiddleware,
)
from agrivibe.agents.orchestrator.memory import FarmerContext, remember_the_farm
from agrivibe.agents.orchestrator.tools import save_requirements
from agrivibe.config import Settings
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat


class AsyncOnlyStore(InMemoryStore):
    """Fails immediately if synchronous get/put is called instead of async aget/aput."""

    def __init__(self):
        super().__init__()
        self.aget_calls: list[tuple[tuple[str, ...], str]] = []
        self.aput_calls: list[tuple[tuple[str, ...], str, dict]] = []

    def get(self, *args, **kwargs):
        raise AssertionError("Synchronous store.get() must not be called on the async /chat path.")

    def put(self, *args, **kwargs):
        raise AssertionError("Synchronous store.put() must not be called on the async /chat path.")

    async def aget(self, namespace, key, **kwargs):
        self.aget_calls.append((namespace, key))
        return await super().aget(namespace, key, **kwargs)

    async def aput(self, namespace, key, value, **kwargs):
        self.aput_calls.append((namespace, key, value))
        return await super().aput(namespace, key, value, **kwargs)


def test_settings_allows_missing_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    settings = Settings(_env_file=None, openai_api_key="test-key", pinecone_api_key="test-key")
    assert settings.database_url is None


def test_settings_masks_database_url_as_secret():
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        database_url="postgresql://user:super-secret@postgres:5432/agrivibe",
    )
    assert settings.database_url is not None
    assert "super-secret" not in repr(settings.database_url)
    assert settings.database_url.get_secret_value().endswith("/agrivibe")


def test_save_requirements_updates_requirements_without_writing_to_store():
    store = AsyncOnlyStore()
    runtime = SimpleNamespace(
        store=store,
        context=FarmerContext(user_id="farmer-async"),
        tool_call_id="call-1",
    )

    command = asyncio.run(
        save_requirements.coroutine(
            field_id="SL-PADDY-MINNERIYA",
            crop="paddy",
            problem="leaf yellowing",
            timeframe="this week",
            runtime=runtime,
        )
    )

    assert command.update["requirements"] == {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "problem": "leaf yellowing",
        "timeframe": "this week",
    }
    assert store.aget_calls == []
    assert store.aput_calls == []
    assert asyncio.run(store.aget(("farmers", "farmer-async"), "farm")) is None


def test_fact_extraction_middleware_awaits_async_store_apis():
    class _SingleFactExtractor:
        async def extract(self, farmer_segments):
            return ExtractedFarmerFacts(
                candidates=[
                    ExtractedFactCandidate(
                        field="variety",
                        value="BG 300",
                        evidence="I grow BG 300",
                        owner="farmer",
                        polarity="positive",
                        certainty="certain",
                        temporal="current",
                        intent="assertion",
                    )
                ]
            )

    store = AsyncOnlyStore()
    middleware = FarmerFactExtractionMiddleware(_SingleFactExtractor())
    state = {"messages": [HumanMessage(content="I grow BG 300.")]}
    runtime = SimpleNamespace(store=store, context=FarmerContext(user_id="farmer-async"))

    asyncio.run(middleware.abefore_agent(state, runtime))

    assert store.aget_calls == [(("farmers", "farmer-async"), "farm")]
    assert store.aput_calls == [(("farmers", "farmer-async"), "farm", {"variety": "BG 300"})]
    saved = asyncio.run(store.aget(("farmers", "farmer-async"), "farm"))
    assert saved is not None
    assert saved.value == {"variety": "BG 300"}


def test_remember_the_farm_awaits_store_aget_and_includes_saved_farm():
    store = AsyncOnlyStore()
    asyncio.run(store.aput(("farmers", "farmer-async"), "farm", {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"}))

    captured = {}

    async def handler(request):
        captured["system_prompt"] = request.system_message.content
        return AIMessage(content="ok")

    request = SimpleNamespace(
        system_prompt="Base prompt.",
        runtime=SimpleNamespace(store=store, context=FarmerContext(user_id="farmer-async")),
        override=lambda **kwargs: SimpleNamespace(**kwargs),
    )

    asyncio.run(remember_the_farm.awrap_model_call(request, handler))

    assert store.aget_calls == [(("farmers", "farmer-async"), "farm")]
    assert "SL-PADDY-MINNERIYA (paddy)" in captured["system_prompt"]
    assert captured["system_prompt"].startswith("Base prompt.")


def test_remember_the_farm_handles_missing_farm_and_missing_store():
    store = AsyncOnlyStore()

    async def run_with(store_arg):
        captured = {}

        async def handler(request):
            captured["system_prompt"] = request.system_message.content
            return AIMessage(content="ok")

        request = SimpleNamespace(
            system_prompt="Base prompt.",
            runtime=SimpleNamespace(store=store_arg, context=FarmerContext(user_id="farmer-new")),
            override=lambda **kwargs: SimpleNamespace(**kwargs),
        )
        await remember_the_farm.awrap_model_call(request, handler)
        return captured["system_prompt"]

    assert asyncio.run(run_with(store)) == "Base prompt."
    assert store.aget_calls == [(("farmers", "farmer-new"), "farm")]
    assert asyncio.run(run_with(None)) == "Base prompt."


def test_build_chat_service_defaults_to_in_memory_dependencies(monkeypatch):
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        guardrails=False,
    )
    fieldsat = asyncio.run(load_fake_fieldsat())
    monkeypatch.setattr(dependencies, "create_chat_model", lambda _s: ScriptedChatModel(replies=[]))
    monkeypatch.setattr(dependencies, "get_vector_store", lambda: FakeVectorStore())
    monkeypatch.setattr(dependencies, "get_reranker", lambda: None)
    monkeypatch.setattr(dependencies, "get_observability", lambda: None)

    service = dependencies.build_chat_service(settings, fieldsat)

    assert isinstance(service.orchestrator.checkpointer, InMemorySaver)
    assert isinstance(service.orchestrator.store, InMemoryStore)


def test_build_chat_service_accepts_injected_store_and_checkpointer(monkeypatch):
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        guardrails=False,
    )
    fieldsat = asyncio.run(load_fake_fieldsat())
    injected_checkpointer = InMemorySaver()
    injected_store = AsyncOnlyStore()
    monkeypatch.setattr(dependencies, "create_chat_model", lambda _s: ScriptedChatModel(replies=[]))
    monkeypatch.setattr(dependencies, "get_vector_store", lambda: FakeVectorStore())
    monkeypatch.setattr(dependencies, "get_reranker", lambda: None)
    monkeypatch.setattr(dependencies, "get_observability", lambda: None)

    service = dependencies.build_chat_service(
        settings,
        fieldsat,
        checkpointer=injected_checkpointer,
        store=injected_store,
    )

    assert service.orchestrator.checkpointer is injected_checkpointer
    assert service.orchestrator.store is injected_store
