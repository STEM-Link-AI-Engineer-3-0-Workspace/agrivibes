"""Case 4, Memory with Manners: farmer facts that survive restarts, update, and can be deleted.

The orchestrator's model is scripted, so these tests prove what the code does with a tool call: what is saved,
what is rejected, what is reused and what is deleted. Whether a real model makes the right call is the golden
set's job (evals/golden.jsonl, tag case4).
"""

import asyncio
import os
from datetime import date

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.facts import check_facts, date_stated, field_stated, parse_date, variety_stated
from agrivibe.agents.weather import build_weather_agent
from agrivibe.db.persistence import open_memory
from agrivibe.dependencies import get_chat_service, get_memory_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService, mention_updates
from agrivibe.service.memory import MemoryService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import calls, chat

MINNERIYA = "SL-PADDY-MINNERIYA"
KALA_WEWA = "SL-PADDY-KALA-WEWA"
STATES_FARM = "I grow BG 300 on my Minneriya field, sown on 10 October."
THREE_FACTS = {"field_id": MINNERIYA, "variety": "BG 300", "sowing_date": "2026-10-10"}
TODAY = date(2026, 12, 12)


def start_app(vector_store, store, checkpointer, orchestrator_replies):
    """Builds AgriVibe with a scripted orchestrator on the given store and checkpointer, behind the API.

    Calling it again with the same store and checkpointer is a restart: new agents, new service, same database.

    Returns:
        The orchestrator's scripted model, to read the prompts it was sent.
    """
    model = ScriptedChatModel(replies=list(orchestrator_replies))
    unused = ScriptedChatModel(replies=[])
    fieldsat = asyncio.run(load_fake_fieldsat())
    agent = build_orchestrator(
        model, fieldsat,
        build_weather_agent(unused, fieldsat), build_farm_context_agent(unused, fieldsat),
        build_fieldoracle_agent(unused, vector_store), build_advisory_agent(unused),
        checkpointer=checkpointer, store=store,
    )
    memory = MemoryService(store, checkpointer)
    service = ChatService(agent, memory=memory)
    app.dependency_overrides[get_chat_service] = lambda: service
    app.dependency_overrides[get_memory_service] = lambda: memory
    return model


def memory_of(client, user_id):
    return client.get(f"/memory/{user_id}").json()["facts"]


# Saving only what the farmer stated


def test_three_stated_facts_are_saved(client, vector_store):
    start_app(vector_store, InMemoryStore(), InMemorySaver(), [
        calls(("remember_farmer_facts", THREE_FACTS)),
        AIMessage(content="Noted: BG 300 on Minneriya, sown 10 October."),
    ])

    body = chat(client, STATES_FARM, user_id="farmer-101")

    assert body["tools_called"] == ["remember_farmer_facts"]
    assert memory_of(client, "farmer-101") == {"field_id": MINNERIYA, "variety": "BG 300", "sowing_date": "2026-10-10"}


def test_a_guessed_fact_is_not_saved(client, vector_store):
    # The farmer only named the field; the model "fills in" a variety and a date it guessed.
    start_app(vector_store, InMemoryStore(), InMemorySaver(), [
        calls(("remember_farmer_facts", THREE_FACTS)),
        AIMessage(content="Which variety did you sow, and when?"),
    ])

    body = chat(client, "Is my Minneriya field stressed?", user_id="farmer-101")

    assert memory_of(client, "farmer-101") == {"field_id": MINNERIYA}
    assert "memory_rejected" in body["guardrails"]


def test_facts_from_another_message_save_nothing(client, vector_store):
    start_app(vector_store, InMemoryStore(), InMemorySaver(), [
        calls(("remember_farmer_facts", THREE_FACTS)),  # none of them is in this message
        AIMessage(content="Hello."),
    ])

    body = chat(client, "Hello, how are you?", user_id="farmer-101")

    assert memory_of(client, "farmer-101") == {}
    assert "memory_rejected" in body["guardrails"]


@pytest.mark.parametrize(("check", "value", "message", "stated"), [
    (field_stated, MINNERIYA, "my Minneriya field", True),
    (field_stated, KALA_WEWA, "I now rent one in Kala Wewa", True),
    (field_stated, MINNERIYA, "my field near the tank", False),
    (variety_stated, "BG 300", "I grow bg300 here", True),
    (variety_stated, "BG 352", "I grow BG 300", False),
    (date_stated, "2026-10-10", "sown on 10 October", True),
    (date_stated, "2026-10-10", "sown on 10th Oct", True),
    (date_stated, "2026-10-10", "sown on 10/10", True),
    (date_stated, "2026-10-12", "sown on 10 October", False),
    (date_stated, "2026-10-10", "sown last week", False),
])
def test_stated_checks(check, value, message, stated):
    assert check(value, message) is stated


@pytest.mark.parametrize(("written", "expected"), [
    ("10 October", "2026-10-10"),  # no year: this year, the day has passed
    ("10th Oct", "2026-10-10"),
    ("October 10", "2026-10-10"),
    ("10/10", "2026-10-10"),
    ("3rd November 2025", "2025-11-03"),
    ("20 December", "2025-12-20"),  # no year and still ahead this year: last season
    ("2026-10-10", "2026-10-10"),
    ("last Monday", None),
    ("31 February", None),
    ("10/13", None),
])
def test_dates_as_farmers_write_them(written, expected):
    parsed = parse_date(written, TODAY)
    assert (parsed.isoformat() if parsed else None) == expected


def test_the_model_never_chooses_the_year():
    # The first eval run: "sown on 10 October" was saved as 2025 by one run. Code now decides the year.
    accepted, _ = check_facts({"sowing_date": "10 October"}, STATES_FARM, TODAY)
    assert accepted == {"sowing_date": "2026-10-10"}


def test_a_sowing_date_that_is_not_a_date_is_rejected():
    accepted, rejected = check_facts({"sowing_date": "last Monday"}, "It was sown last Monday.", TODAY)
    assert accepted == {}
    assert rejected == {"sowing_date": "not a date"}


def test_a_date_with_a_day_the_farmer_did_not_say_is_rejected():
    accepted, rejected = check_facts({"sowing_date": "2026-10-12"}, STATES_FARM, TODAY)
    assert accepted == {}
    assert rejected == {"sowing_date": "the farmer's message does not state it"}


# New information replaces old


def test_a_new_field_replaces_the_old_and_the_answer_says_so(client, vector_store):
    store = InMemoryStore()
    start_app(vector_store, store, InMemorySaver(), [
        calls(("remember_farmer_facts", THREE_FACTS)),
        AIMessage(content="Noted."),
        calls(("remember_farmer_facts", {"field_id": KALA_WEWA})),
        AIMessage(content="Thanks for telling me."),  # the model forgot to mention the change
    ])

    chat(client, STATES_FARM, user_id="farmer-101")
    body = chat(client, "I sold the Minneriya field. I now rent one in Kala Wewa.", user_id="farmer-101")

    assert memory_of(client, "farmer-101")["field_id"] == KALA_WEWA
    assert memory_of(client, "farmer-101")["variety"] == "BG 300"  # untouched facts stay
    assert body["memory_updates"] == [f"field: {MINNERIYA} → {KALA_WEWA}"]
    assert KALA_WEWA in body["answer"]  # added by the backstop, because the model did not say it


def test_the_change_note_is_not_repeated_when_the_answer_already_says_it():
    answer = "Got it, I now use SL-PADDY-KALA-WEWA for you."
    assert mention_updates(answer, [f"field: {MINNERIYA} → {KALA_WEWA}"]) == answer


def test_the_same_fact_again_is_not_a_change(client, vector_store):
    start_app(vector_store, InMemoryStore(), InMemorySaver(), [
        calls(("remember_farmer_facts", THREE_FACTS)), AIMessage(content="Noted."),
        calls(("remember_farmer_facts", THREE_FACTS)), AIMessage(content="Noted again."),
    ])

    chat(client, STATES_FARM, user_id="farmer-101")
    body = chat(client, STATES_FARM, user_id="farmer-101")

    assert body["memory_updates"] == []
    assert body["answer"] == "Noted again."


# Reused in new conversations, for that farmer only, and after a restart


def test_saved_facts_reach_a_new_conversation_after_a_restart_for_that_farmer_only(client, vector_store):
    store, checkpointer = InMemoryStore(), InMemorySaver()  # stand-ins for the Postgres tables
    start_app(vector_store, store, checkpointer, [calls(("remember_farmer_facts", THREE_FACTS)),
                                                   AIMessage(content="Noted.")])
    chat(client, STATES_FARM, user_id="farmer-101")

    # Restart: every agent and service is built again; only the database is the same.
    model = start_app(vector_store, store, checkpointer, [AIMessage(content="Due on 31 October."),
                                                          AIMessage(content="Which field?")])
    chat(client, "When is my top dressing due?", user_id="farmer-101")  # a new thread
    chat(client, "When is my top dressing due?", user_id="farmer-102")

    farmer_101, farmer_102 = (call[0].text for call in model.received)  # each call's system prompt
    assert "field SL-PADDY-MINNERIYA; variety BG 300; sowing date 2026-10-10" in farmer_101
    assert "Saved facts" not in farmer_102


def test_a_conversation_continues_after_a_restart(client, vector_store):
    store, checkpointer = InMemoryStore(), InMemorySaver()
    start_app(vector_store, store, checkpointer, [AIMessage(content="Which field?")])
    first = chat(client, "Should I spray?", user_id="farmer-101")

    model = start_app(vector_store, store, checkpointer, [AIMessage(content="Thanks.")])
    chat(client, "Minneriya", user_id="farmer-101", thread_id=first["thread_id"])

    seen = [m.text for m in model.received[0] if m.type == "human"]
    assert seen == ["Should I spray?", "Minneriya"]


# Deleting


def test_delete_removes_everything_for_that_farmer_only(client, vector_store):
    store, checkpointer = InMemoryStore(), InMemorySaver()
    start_app(vector_store, store, checkpointer, [
        calls(("remember_farmer_facts", THREE_FACTS)), AIMessage(content="Noted."),
        calls(("remember_farmer_facts", THREE_FACTS)), AIMessage(content="Noted."),
    ])
    first = chat(client, STATES_FARM, user_id="farmer-101")
    chat(client, STATES_FARM, user_id="farmer-102")

    deleted = client.delete("/memory/farmer-101").json()

    assert deleted == {"user_id": "farmer-101", "deleted_facts": 3, "deleted_conversations": 1}
    assert memory_of(client, "farmer-101") == {}
    assert checkpointer.get({"configurable": {"thread_id": first["thread_id"]}}) is None
    assert memory_of(client, "farmer-102")["field_id"] == MINNERIYA


def test_after_delete_a_new_question_has_no_saved_field(client, vector_store):
    store = InMemoryStore()
    start_app(vector_store, store, InMemorySaver(), [calls(("remember_farmer_facts", THREE_FACTS)),
                                                     AIMessage(content="Noted.")])
    chat(client, STATES_FARM, user_id="farmer-101")
    client.delete("/memory/farmer-101")

    model = start_app(vector_store, store, InMemorySaver(), [AIMessage(content="Which field is this about?")])
    chat(client, "When is my top dressing due?", user_id="farmer-101")

    assert "Saved facts" not in model.received[0][0].text


def test_deleting_an_unknown_farmer_is_not_an_error(client, vector_store):
    start_app(vector_store, InMemoryStore(), InMemorySaver(), [])
    assert client.delete("/memory/nobody").json() == {"user_id": "nobody", "deleted_facts": 0,
                                                       "deleted_conversations": 0}


# Where the memory lives


def test_without_a_database_url_memory_is_in_process():
    async def kinds():
        async with open_memory(None) as (store, checkpointer):
            return type(store).__name__, type(checkpointer).__name__

    assert asyncio.run(kinds()) == ("InMemoryStore", "InMemorySaver")


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to test against real Postgres")
def test_facts_survive_closing_and_reopening_postgres():
    url = os.environ["TEST_DATABASE_URL"]

    async def write_then_read():
        async with open_memory(url) as (store, checkpointer):
            await MemoryService(store, checkpointer).forget("pg-farmer")
            await store.aput(("farmers", "pg-farmer"), "profile", {"variety": "BG 300"})
        async with open_memory(url) as (store, checkpointer):  # a new pool: like a restarted backend
            memory = MemoryService(store, checkpointer)
            facts = await memory.facts("pg-farmer")
            await memory.forget("pg-farmer")
            return facts, await memory.facts("pg-farmer")

    before, after = asyncio.run(write_then_read())
    assert before == {"variety": "BG 300"}
    assert after == {}


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="set TEST_DATABASE_URL to test against real Postgres")
def test_a_full_chat_on_postgres_is_remembered_after_a_restart(vector_store):
    url = os.environ["TEST_DATABASE_URL"]

    fieldsat = asyncio.run(load_fake_fieldsat())

    def service(store, checkpointer, replies):
        model = ScriptedChatModel(replies=replies)
        unused = ScriptedChatModel(replies=[])
        agent = build_orchestrator(
            model, fieldsat, build_weather_agent(unused, fieldsat), build_farm_context_agent(unused, fieldsat),
            build_fieldoracle_agent(unused, vector_store), build_advisory_agent(unused),
            checkpointer=checkpointer, store=store,
        )
        return ChatService(agent, memory=MemoryService(store, checkpointer)), model

    async def run():
        async with open_memory(url) as (store, checkpointer):
            await MemoryService(store, checkpointer).forget("pg-101")
            first, _ = service(store, checkpointer, [calls(("remember_farmer_facts", THREE_FACTS)),
                                                     AIMessage(content="Noted.")])
            await first.chat(STATES_FARM, "pg-101")
        async with open_memory(url) as (store, checkpointer):  # the restarted backend
            second, model = service(store, checkpointer, [AIMessage(content="Due on 31 October.")])
            await second.chat("When is my top dressing due?", "pg-101")
            await MemoryService(store, checkpointer).forget("pg-101")
            return model.received[0][0].text

    assert "variety BG 300; sowing date 2026-10-10" in asyncio.run(run())
