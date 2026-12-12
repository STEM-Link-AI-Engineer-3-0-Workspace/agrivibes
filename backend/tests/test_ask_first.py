"""Case 5, Ask First: one short clarifying question when an important detail is missing.

The reader model is scripted (each reply is the `Reading` it "understood"), so these tests prove the decision
rules in code: when to ask, what to ask, when to stop asking, and that no specialist runs meanwhile. Whether a
real model reads messages correctly is the golden set's job (evals/golden.jsonl, tag case5).
"""

import asyncio

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.clarify import QUESTIONS, missing_details, waiting_for_reply
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.core.guardrails import orchestrator_guardrails
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import calls, chat

MINNERIYA = "SL-PADDY-MINNERIYA"
WHICH_FIELD = QUESTIONS["field"]
WHAT_PROBLEM = QUESTIONS["problem"]


def reading(question_type, field=None, problem=None):
    """One scripted reader reply: what the reader 'understood' from the farmer's message."""
    return AIMessage(content="", tool_calls=[{"name": "Reading", "id": "reading", "args": {
        "question_type": question_type, "field": field, "problem": problem}}])


def start_app(readings, orchestrator=(), store=None, guardrails=()):
    """AgriVibe with Ask First on: a scripted reader and a scripted orchestrator, behind POST /chat.

    Returns:
        (reader, orchestrator) scripted models, to count calls and read what they were sent.
    """
    reader = ScriptedChatModel(replies=list(readings))
    model = ScriptedChatModel(replies=list(orchestrator))
    unused = ScriptedChatModel(replies=[])
    fieldsat = asyncio.run(load_fake_fieldsat())
    agent = build_orchestrator(
        model, fieldsat,
        build_weather_agent(unused, fieldsat), build_farm_context_agent(unused, fieldsat),
        build_fieldoracle_agent(unused, None), build_advisory_agent(unused),
        checkpointer=InMemorySaver(), store=store if store is not None else InMemoryStore(),
        guardrails=list(guardrails), clarifier=reader,
    )
    service = ChatService(agent)
    app.dependency_overrides[get_chat_service] = lambda: service
    return reader, model


def saved_field(user_id="farmer-201", field_id=MINNERIYA) -> InMemoryStore:
    """A store where this farmer's field is already saved (Case 4)."""
    store = InMemoryStore()
    store.put(("farmers", user_id), "profile", {"field_id": field_id})
    return store


# The acceptance conversation


def test_a_new_farmer_asking_should_i_spray_gets_one_question_and_no_agent_runs(client):
    _, orchestrator = start_app([reading("decision")])

    body = chat(client, "Should I spray?", user_id="farmer-200")

    assert body["status"] == "needs_clarification"
    assert body["answer"] == "Which field is this about?"
    assert body["thread_id"]
    assert body["tools_called"] == []
    assert body["findings"] == {}
    assert orchestrator.calls == 0  # not even the orchestrator's model ran
    assert "clarification_asked" in body["guardrails"]


def test_the_reply_continues_the_thread_with_one_question_about_the_problem(client):
    reader, orchestrator = start_app([reading("decision"), reading("decision", field="Minneriya")])

    first = chat(client, "Should I spray?", user_id="farmer-200")
    second = chat(client, "Minneriya", user_id="farmer-200", thread_id=first["thread_id"])

    assert second["status"] == "needs_clarification"
    assert second["answer"] == WHAT_PROBLEM
    assert second["tools_called"] == []
    assert orchestrator.calls == 0
    # The reader saw the reply together with the original question, so "Minneriya" makes sense.
    sent = reader.received[1][-1].text
    assert "Should I spray?" in sent
    assert '"Which field is this about?" and replied: "Minneriya"' in sent


def test_the_last_reply_starts_the_normal_decision_flow_with_the_whole_conversation(client):
    _, orchestrator = start_app(
        [reading("decision"), reading("decision", field="Minneriya"),
         reading("decision", field="Minneriya", problem="leaf blast")],
        orchestrator=[
            calls(("save_requirements", {"field_id": MINNERIYA, "crop": "paddy", "problem": "leaf blast",
                                         "timeframe": "now"})),
            AIMessage(content="Spray a blast fungicide once the rain stops."),
        ],
    )

    first = chat(client, "Should I spray?", user_id="farmer-200")
    chat(client, "Minneriya", user_id="farmer-200", thread_id=first["thread_id"])
    third = chat(client, "Leaf blast", user_id="farmer-200", thread_id=first["thread_id"])

    assert third["status"] == "answered"
    assert third["tools_called"] == ["save_requirements"]
    assert third["requirements"]["problem"] == "leaf blast"
    history = [m.text for m in orchestrator.received[0] if m.type in ("human", "ai")]
    assert history == ["Should I spray?", WHICH_FIELD, "Minneriya", WHAT_PROBLEM, "Leaf blast"]


def test_a_farmer_with_a_saved_field_is_not_asked_anything_for_a_knowledge_question(client):
    _, orchestrator = start_app([reading("knowledge")], orchestrator=[AIMessage(content="About 30 days after sowing.")],
                                store=saved_field())

    body = chat(client, "When is the first top dressing due?", user_id="farmer-201")

    assert body["status"] == "answered"
    assert body["answer"] == "About 30 days after sowing."
    assert orchestrator.calls == 1


# Never asking what is already known


def test_a_saved_field_is_never_asked_for_but_a_missing_problem_still_is(client):
    start_app([reading("decision")], store=saved_field())

    body = chat(client, "Should I spray?", user_id="farmer-201")

    assert body["answer"] == WHAT_PROBLEM


def test_the_saved_field_belongs_to_that_farmer_only(client):
    start_app([reading("decision", problem="leaf blast")], store=saved_field("farmer-201"))

    body = chat(client, "Should I spray for leaf blast?", user_id="farmer-999")

    assert body["answer"] == WHICH_FIELD


def test_a_field_already_in_this_conversation_is_not_asked_again(client):
    start_app(
        [reading("field_state", field="Minneriya"), reading("decision")],
        orchestrator=[
            calls(("save_requirements", {"field_id": MINNERIYA, "crop": "paddy", "problem": "stress",
                                         "timeframe": "now"})),
            AIMessage(content="It looks a little stressed."),
        ],
    )

    first = chat(client, "Is my Minneriya field stressed?", user_id="farmer-200")
    second = chat(client, "Should I spray?", user_id="farmer-200", thread_id=first["thread_id"])

    assert second["answer"] == WHAT_PROBLEM  # the field came from this thread's requirements


def test_a_complete_question_is_answered_without_asking(client):
    _, orchestrator = start_app([reading("decision", field="Minneriya", problem="spray fungicide")],
                                orchestrator=[AIMessage(content="Wait for the rain to pass.")])

    body = chat(client, "Should I spray fungicide on my Minneriya field this week?", user_id="farmer-200")

    assert body["status"] == "answered"
    assert orchestrator.calls == 1


def test_a_new_farmer_with_a_knowledge_question_is_not_asked_anything(client):
    _, orchestrator = start_app([reading("knowledge")], orchestrator=[AIMessage(content="15 November 2026.")])

    body = chat(client, "When do subsidy claims close?", user_id="farmer-200")

    assert body["status"] == "answered"
    assert orchestrator.calls == 1


# Never more than two questions in a row, and failures


def test_never_more_than_two_questions_in_a_row(client):
    start_app(
        [reading("decision"), reading("decision"), reading("decision")],  # the farmer never says
        orchestrator=[calls(("list_fields", {})), AIMessage(content="I know the Minneriya field. Is it that one?")],
    )

    first = chat(client, "Should I spray?", user_id="farmer-200")
    second = chat(client, "I don't know", user_id="farmer-200", thread_id=first["thread_id"])
    third = chat(client, "Just tell me", user_id="farmer-200", thread_id=first["thread_id"])

    assert [first["status"], second["status"], third["status"]] == ["needs_clarification"] * 2 + ["answered"]
    assert first["answer"] == second["answer"] == WHICH_FIELD
    assert third["tools_called"] == ["list_fields"]  # the orchestrator takes over, as in the baseline
    assert "clarification_limit" in third["guardrails"]


def test_a_broken_reader_does_not_block_the_farmer(client):
    start_app([], orchestrator=[AIMessage(content="Which field do you mean?")])  # the reader has no reply, so it raises

    body = chat(client, "Should I spray?", user_id="farmer-200")

    assert body["status"] == "answered"
    assert body["answer"] == "Which field do you mean?"
    assert "clarify_unavailable" in body["guardrails"]


def test_a_refused_message_is_never_reported_as_a_clarification(client):
    async def flag_everything(text):
        return True

    _, orchestrator = start_app([], guardrails=orchestrator_guardrails(Settings(), flag_everything))

    body = chat(client, "Should I spray?", user_id="farmer-200")

    assert body["status"] == "answered"
    assert body["guardrails"] == ["input_flagged"]
    assert orchestrator.calls == 0


def test_phone_numbers_are_hidden_from_the_reader(client):
    reader, _ = start_app([reading("decision", field="Minneriya")])

    chat(client, "Call me on 0771234567. Should I spray Minneriya?", user_id="farmer-200")

    sent = reader.received[0][-1].text
    assert "0771234567" not in sent
    assert "[REDACTED_PHONE]" in sent


# The rules themselves


@pytest.mark.parametrize(("question_type", "field", "problem", "missing"), [
    ("decision", None, None, ["field", "problem"]),
    ("decision", "Minneriya", None, ["problem"]),
    ("decision", None, "leaf blast", ["field"]),
    ("decision", "Minneriya", "leaf blast", []),
    ("field_state", None, None, ["field"]),
    ("field_state", "Minneriya", None, []),
    ("knowledge", None, None, []),
    ("other", None, None, []),
])
def test_what_each_question_type_needs(question_type, field, problem, missing):
    assert missing_details(question_type, field, problem) == missing


def test_waiting_for_reply_only_when_the_turn_ended_with_the_question():
    pending = {"original": "Should I spray?", "field": None, "problem": None, "asked": 1, "last_question": WHICH_FIELD}
    assert waiting_for_reply({"clarification": pending, "messages": [AIMessage(content=WHICH_FIELD)]})
    assert not waiting_for_reply({"clarification": pending, "messages": [AIMessage(content="I can't help with that.")]})
    assert not waiting_for_reply({"clarification": None, "messages": [AIMessage(content=WHICH_FIELD)]})
