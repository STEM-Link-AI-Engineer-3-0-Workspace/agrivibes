"""Unit tests for Case 4 Phase 3.2b.1 + Security Correction: moderation-gated farmer-fact extraction."""

import asyncio
import logging
from collections.abc import Sequence

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe import dependencies
from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator import fact_extraction as fact_extraction_module
from agrivibe.agents.orchestrator.fact_extraction import (
    ExtractedFactCandidate,
    ExtractedFarmerFacts,
    LLMFarmerFactExtractor,
)
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.core.guardrails import REFUSAL, orchestrator_guardrails
from agrivibe.service.chatting import ChatService
from agrivibe.service.farmer_lock import PerFarmerAsyncLock
from tests.fakes import FakeVectorStore, ScriptedChatModel, load_fake_fieldsat

GUARDRAILS_ON = Settings(_env_file=None, guardrails=True)


async def _always_flagged(_text: str) -> bool:
    return True


async def _never_flagged(_text: str) -> bool:
    return False


def _candidate(
    *,
    field: str = "variety",
    value: str = "BG 300",
    evidence: str = "I grow BG 300",
    owner: str = "farmer",
    polarity: str = "positive",
    certainty: str = "certain",
    temporal: str = "current",
    intent: str = "assertion",
) -> ExtractedFactCandidate:
    return ExtractedFactCandidate(
        field=field,
        value=value,
        evidence=evidence,
        owner=owner,
        polarity=polarity,
        certainty=certainty,
        temporal=temporal,
        intent=intent,
    )


class _ScriptedExtractor:
    """Fake FarmerFactExtractor returning scripted results or raising on demand."""

    def __init__(self, responses: Sequence[ExtractedFarmerFacts | Exception]):
        self._responses = list(responses)
        self.calls: list[tuple[str, ...]] = []

    async def extract(self, farmer_segments: Sequence[str]) -> ExtractedFarmerFacts:
        self.calls.append(tuple(farmer_segments))
        response = self._responses[len(self.calls) - 1]
        if isinstance(response, Exception):
            raise response
        return response


class _RecordingOrchestrator:
    """Minimal fake orchestrator that records the exact config and FarmerContext passed to ainvoke."""

    def __init__(self, reply: str = "Noted."):
        self.reply = reply
        self.invocations: list[dict] = []

    async def ainvoke(self, payload, config, context):
        self.invocations.append({"payload": payload, "config": config, "context": context})
        return {
            "messages": [
                HumanMessage(content=payload["messages"][0]["content"]),
                AIMessage(content=self.reply),
            ],
            "requirements": None,
            "findings": {},
        }


class _DelayedAsyncStore(InMemoryStore):
    """InMemoryStore that yields to the event loop during aget() to expose interleaving races."""

    def __init__(self, read_delay: float = 0.03):
        super().__init__()
        self.read_delay = read_delay

    async def aget(self, namespace, key, **kwargs):
        result = await super().aget(namespace, key, **kwargs)
        await asyncio.sleep(self.read_delay)
        return result


class _FailingWriteStore(InMemoryStore):
    """InMemoryStore whose aput() raises to verify persistence-failure resilience."""

    async def aput(self, namespace, key, value, **kwargs):
        raise RuntimeError("simulated store write error")


def _build_service(
    store: InMemoryStore | None,
    replies: list[AIMessage],
    *,
    fact_extractor=None,
    farmer_lock: PerFarmerAsyncLock | None = None,
    moderate=None,
    advisory_replies: list[AIMessage] | None = None,
):
    model = ScriptedChatModel(replies=replies)
    fieldsat = asyncio.run(load_fake_fieldsat())
    guards = orchestrator_guardrails(GUARDRAILS_ON, moderate) if moderate is not None else []
    orchestrator = build_orchestrator(
        model,
        fieldsat,
        build_weather_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_farm_context_agent(ScriptedChatModel(replies=[]), fieldsat),
        build_fieldoracle_agent(ScriptedChatModel(replies=[]), FakeVectorStore()),
        build_advisory_agent(ScriptedChatModel(replies=list(advisory_replies or []))),
        checkpointer=InMemorySaver(),
        store=store,
        guardrails=guards,
        fact_extractor=fact_extractor,
        farmer_lock=farmer_lock,
    )
    service = ChatService(orchestrator)
    return service, model


# --- Moderation security ordering ---


def test_moderation_rejected_message_does_not_invoke_extractor_or_modify_memory():
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-mod"), "farm", {"variety": "BG 300"}))
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(
                candidates=[
                    _candidate(
                        field="variety",
                        value="BG 450",
                        evidence="Actually, I grow BG 450",
                        intent="correction",
                    )
                ]
            )
        ]
    )
    service, model = _build_service(
        store,
        [AIMessage(content="Should never be sent.")],
        fact_extractor=extractor,
        moderate=_always_flagged,
    )

    reply = asyncio.run(service.chat("Actually, I grow BG 450. [abusive content]", user_id="farmer-mod"))

    assert reply.answer == REFUSAL
    assert reply.guardrails == ["input_flagged"]
    assert extractor.calls == []
    assert model.calls == 0
    saved = asyncio.run(store.aget(("farmers", "farmer-mod"), "farm"))
    assert saved is not None
    assert saved.value == {"variety": "BG 300"}
    state = service.orchestrator.get_state({"configurable": {"thread_id": reply.thread_id}})
    assert state.values.get("memory_update") is None


def test_moderation_accepted_message_persists_facts_with_same_turn_visibility():
    store = InMemoryStore()
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(
                candidates=[
                    _candidate(field="variety", value="BG 300", evidence="I grow BG 300"),
                    _candidate(field="sowing_date", value="2026-10-10", evidence="sowed on 10 October 2026"),
                ]
            )
        ]
    )
    service, model = _build_service(
        store,
        [AIMessage(content="Saved your BG 300 paddy details.")],
        fact_extractor=extractor,
        moderate=_never_flagged,
    )

    reply = asyncio.run(service.chat("I grow BG 300 and sowed on 10 October 2026.", user_id="farmer-1"))

    assert reply.answer == "Saved your BG 300 paddy details."
    assert reply.guardrails == []
    saved = asyncio.run(store.aget(("farmers", "farmer-1"), "farm"))
    assert saved is not None
    assert saved.value == {"variety": "BG 300", "sowing_date": "2026-10-10"}
    # Facts persisted after moderation and before model call are visible to remember_the_farm on the same turn.
    system_prompt = model.received[0][0].text
    assert "variety: BG 300" in system_prompt
    assert "sowing_date: 2026-10-10" in system_prompt


# --- Rejection, merge, and update behavior ---


def test_chat_service_does_not_persist_rejected_or_unsupported_facts():
    store = InMemoryStore()
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(
                candidates=[
                    _candidate(field="variety", value="BG 300", evidence="My neighbour grows BG 300", owner="third_party"),
                    _candidate(field="sowing_date", value="2026-10-01", evidence="planted last October"),
                    _candidate(field="crop", value="tea", evidence="I farm tea"),
                ]
            )
        ]
    )
    service, _ = _build_service(store, [AIMessage(content="Noted.")], fact_extractor=extractor)

    asyncio.run(service.chat("My neighbour grows BG 300 and planted last October.", user_id="farmer-2"))

    assert asyncio.run(store.aget(("farmers", "farmer-2"), "farm")) is None


def test_chat_service_preserves_existing_facts_when_adding_one_new_field():
    store = InMemoryStore()
    asyncio.run(
        store.aput(
            ("farmers", "farmer-3"),
            "farm",
            {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy", "schema_version": 1},
        )
    )
    extractor = _ScriptedExtractor(
        [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")])]
    )
    service, _ = _build_service(store, [AIMessage(content="Noted.")], fact_extractor=extractor)

    asyncio.run(service.chat("I grow BG 300.", user_id="farmer-3"))

    saved = asyncio.run(store.aget(("farmers", "farmer-3"), "farm"))
    assert saved is not None
    assert saved.value == {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "variety": "BG 300",
        "schema_version": 1,
    }


def test_chat_service_updates_existing_fact_without_losing_unrelated_fields():
    store = InMemoryStore()
    asyncio.run(
        store.aput(
            ("farmers", "farmer-4"),
            "farm",
            {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy", "variety": "BG 300", "sowing_date": "2026-10-10"},
        )
    )
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(
                candidates=[
                    _candidate(
                        field="variety",
                        value="BG 300",
                        evidence="not BG 300",
                        polarity="negative",
                        intent="retraction",
                    ),
                    _candidate(
                        field="variety",
                        value="BG 450",
                        evidence="Actually, I grow BG 450",
                        polarity="positive",
                        intent="correction",
                    ),
                ]
            )
        ]
    )
    service, _ = _build_service(store, [AIMessage(content="Updated.")], fact_extractor=extractor)

    asyncio.run(service.chat("Actually, I grow BG 450, not BG 300.", user_id="farmer-4"))

    saved = asyncio.run(store.aget(("farmers", "farmer-4"), "farm"))
    assert saved is not None
    assert saved.value == {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "variety": "BG 450",
        "sowing_date": "2026-10-10",
    }


# --- Failure resilience ---


def test_extraction_failure_does_not_break_chat_or_log_private_content(caplog):
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-5"), "farm", {"variety": "BG 300"}))
    extractor = _ScriptedExtractor([RuntimeError("LLM backend timeout")])
    service, _ = _build_service(store, [AIMessage(content="Normal chat reply.")], fact_extractor=extractor)
    private_message = "Secret farm note 077 999 8888: I grow BG 450."

    with caplog.at_level(logging.WARNING, logger="agrivibe.agents.orchestrator.fact_extraction"):
        reply = asyncio.run(service.chat(private_message, user_id="farmer-5"))

    assert reply.answer == "Normal chat reply."
    saved = asyncio.run(store.aget(("farmers", "farmer-5"), "farm"))
    assert saved is not None
    assert saved.value == {"variety": "BG 300"}
    assert any("Farmer fact extraction failed (RuntimeError)." in rec.message for rec in caplog.records)
    for rec in caplog.records:
        assert "Secret farm note" not in rec.message
        assert "077 999 8888" not in rec.message
        assert "BG 450" not in rec.message


def test_evaluation_exception_does_not_break_chat_or_log_private_content(monkeypatch, caplog):
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-eval"), "farm", {"variety": "BG 300"}))
    extractor = _ScriptedExtractor(
        [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 450", evidence="I grow BG 450")])]
    )

    def _boom(_extracted, _segments):
        raise ValueError("unexpected internal evaluator failure with BG 450")

    monkeypatch.setattr(fact_extraction_module, "evaluate_extracted_facts", _boom)
    service, _ = _build_service(store, [AIMessage(content="Chat still works.")], fact_extractor=extractor)

    with caplog.at_level(logging.WARNING, logger="agrivibe.agents.orchestrator.fact_extraction"):
        reply = asyncio.run(service.chat("Private note: I grow BG 450.", user_id="farmer-eval"))

    assert reply.answer == "Chat still works."
    saved = asyncio.run(store.aget(("farmers", "farmer-eval"), "farm"))
    assert saved is not None
    assert saved.value == {"variety": "BG 300"}
    assert any("Farmer fact evaluation failed (ValueError)." in rec.message for rec in caplog.records)
    for rec in caplog.records:
        assert "Private note" not in rec.message
        assert "BG 450" not in rec.message


def test_persistence_failure_does_not_break_chat_or_log_private_content(caplog):
    store = _FailingWriteStore()
    extractor = _ScriptedExtractor(
        [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 450", evidence="I grow BG 450")])]
    )
    service, _ = _build_service(store, [AIMessage(content="Reply despite DB write failure.")], fact_extractor=extractor)

    with caplog.at_level(logging.WARNING, logger="agrivibe.agents.orchestrator.fact_extraction"):
        reply = asyncio.run(service.chat("Private note: I grow BG 450.", user_id="farmer-write-fail"))

    assert reply.answer == "Reply despite DB write failure."
    assert any("Farmer memory persistence failed (RuntimeError)." in rec.message for rec in caplog.records)
    for rec in caplog.records:
        assert "Private note" not in rec.message
        assert "BG 450" not in rec.message


def test_missing_store_does_not_break_chat():
    extractor = _ScriptedExtractor([ExtractedFarmerFacts(candidates=[_candidate()])])
    service, _ = _build_service(None, [AIMessage(content="Chat works without store.")], fact_extractor=extractor)

    reply = asyncio.run(service.chat("I grow BG 300.", user_id="farmer-6"))

    assert reply.answer == "Chat works without store."
    assert extractor.calls == []


# --- Isolation, concurrency, and cancellation safety ---


def test_chat_service_isolates_memory_by_farmer_id():
    store = InMemoryStore()
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")]),
            ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 352", evidence="I grow BG 352")]),
        ]
    )
    service, _ = _build_service(
        store,
        [AIMessage(content="Saved A."), AIMessage(content="Saved B.")],
        fact_extractor=extractor,
    )

    asyncio.run(service.chat("I grow BG 300.", user_id="farmer-a"))
    asyncio.run(service.chat("I grow BG 352.", user_id="farmer-b"))

    saved_a = asyncio.run(store.aget(("farmers", "farmer-a"), "farm"))
    saved_b = asyncio.run(store.aget(("farmers", "farmer-b"), "farm"))
    assert saved_a is not None and saved_a.value == {"variety": "BG 300"}
    assert saved_b is not None and saved_b.value == {"variety": "BG 352"}


def test_chat_service_concurrent_updates_same_farmer_preserve_both_facts():
    store = _DelayedAsyncStore(read_delay=0.03)
    lock = PerFarmerAsyncLock()

    class _MessageBasedExtractor:
        async def extract(self, farmer_segments: Sequence[str]) -> ExtractedFarmerFacts:
            text = " ".join(farmer_segments)
            if "BG 300" in text:
                return ExtractedFarmerFacts(
                    candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")]
                )
            return ExtractedFarmerFacts(
                candidates=[_candidate(field="sowing_date", value="2026-10-10", evidence="sowed on 10 October 2026")]
            )

    service, _ = _build_service(
        store,
        [AIMessage(content="Reply 1."), AIMessage(content="Reply 2.")],
        fact_extractor=_MessageBasedExtractor(),
        farmer_lock=lock,
    )

    async def run():
        await asyncio.gather(
            service.chat("I grow BG 300.", user_id="farmer-concurrent"),
            service.chat("I sowed on 10 October 2026.", user_id="farmer-concurrent"),
        )
        return await store.aget(("farmers", "farmer-concurrent"), "farm")

    saved = asyncio.run(run())
    assert saved is not None
    assert saved.value == {"variety": "BG 300", "sowing_date": "2026-10-10"}
    assert lock.active_lock_count == 0


def test_per_farmer_lock_does_not_block_different_farmers():
    lock = PerFarmerAsyncLock()
    farmer_b_acquired = asyncio.Event()

    async def run():
        async def hold_farmer_a():
            async with lock.acquire("farmer-a"):
                await asyncio.wait_for(farmer_b_acquired.wait(), timeout=1.0)

        async def run_farmer_b():
            async with lock.acquire("farmer-b"):
                farmer_b_acquired.set()

        await asyncio.gather(hold_farmer_a(), run_farmer_b())

    asyncio.run(run())
    assert lock.active_lock_count == 0


def test_per_farmer_lock_cancellation_while_waiting_does_not_leak_or_corrupt():
    lock = PerFarmerAsyncLock()

    async def run():
        holder_acquired = asyncio.Event()
        release_holder = asyncio.Event()
        waiter_started = asyncio.Event()

        async def holder():
            async with lock.acquire("farmer-cancel"):
                holder_acquired.set()
                await release_holder.wait()

        async def cancelled_waiter():
            waiter_started.set()
            async with lock.acquire("farmer-cancel"):
                pass

        holder_task = asyncio.create_task(holder())
        await holder_acquired.wait()

        waiter_task = asyncio.create_task(cancelled_waiter())
        await waiter_started.wait()
        await asyncio.sleep(0)  # Let waiter enter lock.acquire() and block on the held lock.

        waiter_task.cancel()
        try:
            await waiter_task
        except asyncio.CancelledError:
            pass

        # Registry still tracks the active holder and is not prematurely deleted or leaked.
        assert lock.active_lock_count == 1

        release_holder.set()
        await holder_task
        assert lock.active_lock_count == 0

        # Subsequent acquisition succeeds cleanly after cancellation.
        async with lock.acquire("farmer-cancel"):
            assert lock.active_lock_count == 1
        assert lock.active_lock_count == 0

    asyncio.run(run())


# --- DI and orchestrator forwarding ---


def test_build_chat_service_wires_shared_store_and_llm_extractor(monkeypatch):
    settings = Settings(
        _env_file=None,
        openai_api_key="test-key",
        pinecone_api_key="test-key",
        guardrails=False,
    )
    fieldsat = asyncio.run(load_fake_fieldsat())
    injected_store = InMemoryStore()
    captured: list[dict] = []
    real_build_orchestrator = dependencies.build_orchestrator

    def spy_build_orchestrator(*args, **kwargs):
        captured.append({"store": kwargs.get("store"), "fact_extractor": kwargs.get("fact_extractor")})
        return real_build_orchestrator(*args, **kwargs)

    monkeypatch.setattr(dependencies, "build_orchestrator", spy_build_orchestrator)
    monkeypatch.setattr(dependencies, "create_chat_model", lambda _s: ScriptedChatModel(replies=[]))
    monkeypatch.setattr(dependencies, "get_vector_store", lambda: FakeVectorStore())
    monkeypatch.setattr(dependencies, "get_reranker", lambda: None)
    monkeypatch.setattr(dependencies, "get_observability", lambda: None)

    service_with_injected = dependencies.build_chat_service(settings, fieldsat, store=injected_store)
    assert service_with_injected.orchestrator.store is injected_store
    assert captured[0]["store"] is injected_store
    assert isinstance(captured[0]["fact_extractor"], LLMFarmerFactExtractor)
    assert "FarmerFactExtractionMiddleware.before_agent" in service_with_injected.orchestrator.nodes

    service_with_default = dependencies.build_chat_service(settings, fieldsat)
    assert isinstance(service_with_default.orchestrator.store, InMemoryStore)
    assert captured[1]["store"] is service_with_default.orchestrator.store
    assert isinstance(captured[1]["fact_extractor"], LLMFarmerFactExtractor)
    assert "FarmerFactExtractionMiddleware.before_agent" in service_with_default.orchestrator.nodes


def test_chat_service_passes_expected_user_id_and_thread_id_to_orchestrator():
    orchestrator = _RecordingOrchestrator()
    service = ChatService(orchestrator)

    first = asyncio.run(service.chat("Hello", user_id="farmer-77", thread_id="thread-explicit-1"))
    second = asyncio.run(service.chat("Hello again", user_id="farmer-88", thread_id=None))

    assert first.user_id == "farmer-77"
    assert first.thread_id == "thread-explicit-1"
    assert orchestrator.invocations[0]["context"].user_id == "farmer-77"
    assert orchestrator.invocations[0]["config"]["configurable"]["thread_id"] == "thread-explicit-1"

    assert second.user_id == "farmer-88"
    assert second.thread_id
    assert second.thread_id != "thread-explicit-1"
    assert orchestrator.invocations[1]["context"].user_id == "farmer-88"
    assert orchestrator.invocations[1]["config"]["configurable"]["thread_id"] == second.thread_id


# --- Phase 3.2b.3 Memory Update Acknowledgement Tests ---


def test_acknowledgement_on_new_fact_and_cleared_on_next_turn():
    store = InMemoryStore()
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(
                candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")]
            ),
            ExtractedFarmerFacts(),
        ]
    )
    service, model = _build_service(
        store,
        [AIMessage(content="Saved your BG 300 variety."), AIMessage(content="How can I help today?")],
        fact_extractor=extractor,
    )

    turn1 = asyncio.run(service.chat("I grow BG 300.", user_id="farmer-ack-1"))
    turn1_prompt = model.received[0][0].text
    assert "Committed farm-memory updates for this turn:" in turn1_prompt
    assert "- Saved variety: BG 300" in turn1_prompt

    state_after_turn1 = service.orchestrator.get_state({"configurable": {"thread_id": turn1.thread_id}})
    assert state_after_turn1.values["memory_update"] == {"added": {"variety": "BG 300"}, "updated": {}}

    # Turn 2 on the same thread with no new facts must clear memory_update and omit acknowledgement.
    asyncio.run(service.chat("What is the weather like?", user_id="farmer-ack-1", thread_id=turn1.thread_id))
    turn2_prompt = model.received[1][0].text
    assert "Committed farm-memory updates for this turn:" not in turn2_prompt
    state_after_turn2 = service.orchestrator.get_state({"configurable": {"thread_id": turn1.thread_id}})
    assert state_after_turn2.values["memory_update"] is None


def test_acknowledgement_on_explicit_correction_shows_old_and_new_values():
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-ack-corr"), "farm", {"variety": "BG 300", "crop": "paddy"}))
    extractor = _ScriptedExtractor(
        [
            ExtractedFarmerFacts(
                candidates=[
                    _candidate(
                        field="variety",
                        value="BG 300",
                        evidence="not BG 300",
                        polarity="negative",
                        intent="retraction",
                    ),
                    _candidate(
                        field="variety",
                        value="BG 450",
                        evidence="Actually, I grow BG 450",
                        polarity="positive",
                        intent="correction",
                    ),
                ]
            )
        ]
    )
    service, model = _build_service(
        store,
        [AIMessage(content="Updated your variety to BG 450.")],
        fact_extractor=extractor,
    )

    reply = asyncio.run(service.chat("Actually, I grow BG 450, not BG 300.", user_id="farmer-ack-corr"))
    prompt = model.received[0][0].text
    assert "Committed farm-memory updates for this turn:" in prompt
    assert "- Updated variety: BG 300 -> BG 450" in prompt
    state = service.orchestrator.get_state({"configurable": {"thread_id": reply.thread_id}})
    assert state.values["memory_update"] == {"added": {}, "updated": {"variety": ["BG 300", "BG 450"]}}


def test_no_acknowledgement_for_unchanged_rejected_or_failed_updates():
    # 1. Repeated unchanged fact
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-unchanged"), "farm", {"variety": "BG 300"}))
    service_same, model_same = _build_service(
        store,
        [AIMessage(content="Okay.")],
        fact_extractor=_ScriptedExtractor(
            [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")])]
        ),
    )
    reply_same = asyncio.run(service_same.chat("I grow BG 300.", user_id="farmer-unchanged"))
    assert "Committed farm-memory updates" not in model_same.received[0][0].text
    assert service_same.orchestrator.get_state({"configurable": {"thread_id": reply_same.thread_id}}).values["memory_update"] is None

    # 2. Rejected / uncertain fact
    service_rej, model_rej = _build_service(
        InMemoryStore(),
        [AIMessage(content="Please confirm.")],
        fact_extractor=_ScriptedExtractor(
            [
                ExtractedFarmerFacts(
                    candidates=[
                        _candidate(
                            field="variety",
                            value="BG 300",
                            evidence="I might grow BG 300",
                            certainty="uncertain",
                        )
                    ]
                )
            ]
        ),
    )
    reply_rej = asyncio.run(service_rej.chat("I might grow BG 300.", user_id="farmer-rej"))
    assert "Committed farm-memory updates" not in model_rej.received[0][0].text
    assert "uncertain" not in model_rej.received[0][0].text
    assert service_rej.orchestrator.get_state({"configurable": {"thread_id": reply_rej.thread_id}}).values["memory_update"] is None

    # 3. Store aput() failure must NEVER emit acknowledgement
    service_fail_write, model_fail_write = _build_service(
        _FailingWriteStore(),
        [AIMessage(content="Reply without false ack.")],
        fact_extractor=_ScriptedExtractor(
            [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")])]
        ),
    )
    reply_fw = asyncio.run(service_fail_write.chat("I grow BG 300.", user_id="farmer-fw"))
    assert "Committed farm-memory updates" not in model_fail_write.received[0][0].text
    assert service_fail_write.orchestrator.get_state({"configurable": {"thread_id": reply_fw.thread_id}}).values["memory_update"] is None

    # 4. Extractor failure must NEVER emit acknowledgement
    service_fail_ext, model_fail_ext = _build_service(
        InMemoryStore(),
        [AIMessage(content="Reply after extractor failure.")],
        fact_extractor=_ScriptedExtractor([RuntimeError("timeout")]),
    )
    reply_fe = asyncio.run(service_fail_ext.chat("I grow BG 300.", user_id="farmer-fe"))
    assert "Committed farm-memory updates" not in model_fail_ext.received[0][0].text
    assert service_fail_ext.orchestrator.get_state({"configurable": {"thread_id": reply_fe.thread_id}}).values["memory_update"] is None


def test_concurrent_updates_emit_scoped_acknowledgements_without_clobbering():
    store = _DelayedAsyncStore(read_delay=0.03)
    lock = PerFarmerAsyncLock()

    class _MessageBasedExtractor:
        async def extract(self, farmer_segments: Sequence[str]) -> ExtractedFarmerFacts:
            text = " ".join(farmer_segments)
            if "BG 300" in text:
                return ExtractedFarmerFacts(
                    candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")]
                )
            return ExtractedFarmerFacts(
                candidates=[_candidate(field="sowing_date", value="2026-10-10", evidence="sowed on 10 October 2026")]
            )

    service, _ = _build_service(
        store,
        [AIMessage(content="Reply 1."), AIMessage(content="Reply 2.")],
        fact_extractor=_MessageBasedExtractor(),
        farmer_lock=lock,
    )

    async def run():
        reply_1, reply_2 = await asyncio.gather(
            service.chat("I grow BG 300.", user_id="farmer-conc-ack"),
            service.chat("I sowed on 10 October 2026.", user_id="farmer-conc-ack"),
        )
        saved = await store.aget(("farmers", "farmer-conc-ack"), "farm")
        return reply_1, reply_2, saved

    reply_1, reply_2, saved = asyncio.run(run())
    assert saved is not None
    assert saved.value == {"variety": "BG 300", "sowing_date": "2026-10-10"}
    state_1 = service.orchestrator.get_state({"configurable": {"thread_id": reply_1.thread_id}})
    state_2 = service.orchestrator.get_state({"configurable": {"thread_id": reply_2.thread_id}})
    assert state_1.values["memory_update"] == {"added": {"variety": "BG 300"}, "updated": {}}
    assert state_2.values["memory_update"] == {"added": {"sowing_date": "2026-10-10"}, "updated": {}}


def test_return_direct_advisory_acknowledges_committed_update_without_corrupting_history():
    advisory_call = AIMessage(
        content="",
        tool_calls=[{"name": "ask_advisory_agent", "args": {"decision": "Should I spray today?"}, "id": "adv-1"}],
    )

    # 1. Committed update + return_direct=True -> note prepended to answer, no duplicate AI messages in history.
    store = InMemoryStore()
    service, _ = _build_service(
        store,
        [advisory_call],
        fact_extractor=_ScriptedExtractor(
            [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")])]
        ),
        advisory_replies=[AIMessage(content="Wait until tomorrow due to rain.")],
    )
    reply = asyncio.run(service.chat("I grow BG 300. Should I spray today?", user_id="farmer-adv-ok"))

    assert reply.tools_called == ["ask_advisory_agent"]
    assert reply.answer == "I have saved your variety (BG 300).\n\nWait until tomorrow due to rain."
    messages = service.orchestrator.get_state({"configurable": {"thread_id": reply.thread_id}}).values["messages"]
    assert [m.type for m in messages] == ["human", "ai", "tool"]
    assert messages[-1].text == "Wait until tomorrow due to rain."

    # 2. Failed aput() + return_direct=True -> NO acknowledgement note claimed.
    service_fail, _ = _build_service(
        _FailingWriteStore(),
        [advisory_call],
        fact_extractor=_ScriptedExtractor(
            [ExtractedFarmerFacts(candidates=[_candidate(field="variety", value="BG 300", evidence="I grow BG 300")])]
        ),
        advisory_replies=[AIMessage(content="Wait until tomorrow due to rain.")],
    )
    reply_fail = asyncio.run(service_fail.chat("I grow BG 300. Should I spray today?", user_id="farmer-adv-fail"))
    assert reply_fail.answer == "Wait until tomorrow due to rain."
