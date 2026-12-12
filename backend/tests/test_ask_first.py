"""Case 5 · Ask First: one short question when a field or problem is missing, before any specialist runs.

The classifier is a stub that reads keywords, so these tests check AskFirst's rules, the thread
memory and the /chat contract without a model. The real classifier is tested by the golden set.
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
from agrivibe.agents.orchestrator.intake import MAX_QUESTIONS, NEEDS, QUESTIONS, Intake, missing_details
from agrivibe.agents.weather import build_weather_agent
from agrivibe.dependencies import get_chat_service
from agrivibe.main import app
from agrivibe.service.chatting import ChatService
from tests.fakes import ScriptedChatModel, load_fake_fieldsat
from tests.test_chat import FIELD_STATE, MINNERIYA, REQUIREMENTS, calls, chat

PLACES = {"minneriya": MINNERIYA, "sl-paddy-minneriya": MINNERIYA, "kala wewa": "Kala Wewa"}
PROBLEMS = ("leaf blast", "fungicide", "urea", "fertiliser", "brown planthopper")


async def keyword_classifier(messages: list[str]) -> Intake:
    """Stands in for the model: reads the farmer's messages for a question type, a place and a problem."""
    text = " ".join(messages).lower()
    question = messages[0].lower()
    if question.startswith("should i"):
        kind = "decision"
    elif "stressed" in question or "rain" in question:
        kind = "field_state"
    elif question.startswith(("what", "when", "how much")):
        kind = "knowledge"
    else:
        kind = "other"
    field = next((value for key, value in PLACES.items() if key in text), None)
    problem = next((p for p in PROBLEMS if p in text), None)
    return Intake(question_type=kind, field=field, problem=problem)


def use_ask_first(vector_store, store=None, classify=keyword_classifier, **replies):
    """The orchestrator with AskFirst, scripted models and fake FieldSat, behind POST /chat."""
    names = ["orchestrator", "weather", "farm_context", "knowledge", "advisory"]
    models = {name: ScriptedChatModel(replies=list(replies.get(name, []))) for name in names}
    fieldsat = asyncio.run(load_fake_fieldsat())
    agent = build_orchestrator(
        models["orchestrator"],
        fieldsat,
        build_weather_agent(models["weather"], fieldsat),
        build_farm_context_agent(models["farm_context"], fieldsat),
        build_fieldoracle_agent(models["knowledge"], vector_store),
        build_advisory_agent(models["advisory"]),
        checkpointer=InMemorySaver(),
        store=store if store is not None else InMemoryStore(),
        ask_first=classify,
    )
    app.dependency_overrides[get_chat_service] = lambda: ChatService(agent)
    return models


# ---- The rules, without an agent ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("intake", "field_known", "missing"),
    [
        (Intake(question_type="decision"), False, ["field", "problem"]),
        (Intake(question_type="decision", field="Minneriya"), False, ["problem"]),
        (Intake(question_type="decision", problem="fungicide"), True, []),
        (Intake(question_type="field_state"), False, ["field"]),
        (Intake(question_type="field_state"), True, []),
        (Intake(question_type="knowledge"), False, []),
        (Intake(question_type="other"), False, []),
    ],
)
def test_each_question_type_needs_its_own_details(intake, field_known, missing):
    assert missing_details(intake, field_known) == missing


def test_decision_needs_field_and_problem_and_knowledge_needs_nothing():
    assert NEEDS["decision"] == ("field", "problem")
    assert NEEDS["field_state"] == ("field",)
    assert NEEDS["knowledge"] == ()


# ---- The acceptance examples ---------------------------------------------------------------------


def test_new_farmer_should_i_spray_is_asked_which_field_and_no_agent_runs(client, vector_store):
    models = use_ask_first(vector_store)

    body = chat(client, "Should I spray?", user_id="farmer-new")

    assert body["status"] == "needs_clarification"
    assert body["asking_for"] == "field"
    assert body["answer"] == QUESTIONS["field"] == "Which field is this about?"
    assert body["thread_id"]
    assert body["tools_called"] == []
    assert body["findings"] == {}
    assert all(model.calls == 0 for model in models.values())  # not even the orchestrator's model ran


def test_reply_on_the_same_thread_asks_only_for_the_problem(client, vector_store):
    models = use_ask_first(vector_store)
    first = chat(client, "Should I spray?", user_id="farmer-new")

    second = chat(client, "Minneriya", user_id="farmer-new", thread_id=first["thread_id"])

    assert second["status"] == "needs_clarification"
    assert second["asking_for"] == "problem"
    assert second["answer"] == QUESTIONS["problem"]
    assert second["tools_called"] == []
    assert all(model.calls == 0 for model in models.values())


def test_third_reply_runs_the_normal_decision_flow(client, vector_store):
    models = use_ask_first(
        vector_store,
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "problem": "leaf blast"})),
            AIMessage(content="Wait: heavy rain is forecast."),
        ],
    )
    thread = chat(client, "Should I spray?", user_id="farmer-new")["thread_id"]
    chat(client, "Minneriya", user_id="farmer-new", thread_id=thread)

    third = chat(client, "Leaf blast", user_id="farmer-new", thread_id=thread)

    assert third["status"] == "answered"
    assert third["asking_for"] is None
    assert third["tools_called"] == ["save_requirements"]
    # The orchestrator sees the whole exchange, so it knows the field and the problem.
    sent = " ".join(str(message.content) for message in models["orchestrator"].received[0])
    assert "Should I spray?" in sent and "Minneriya" in sent and "Leaf blast" in sent


def test_farmer_with_a_saved_field_is_not_asked(client, vector_store):
    store = InMemoryStore()
    store.put(("farmers", "farmer-101"), "farm", {"field_id": MINNERIYA, "crop": "paddy"})
    use_ask_first(vector_store, store=store, **FIELD_STATE)

    body = chat(client, "Is my field stressed?", user_id="farmer-101")

    assert body["status"] == "answered"
    assert body["tools_called"] == ["save_requirements", "ask_farm_context_agent", "ask_weather_agent"]


def test_knowledge_question_is_never_asked_about(client, vector_store):
    use_ask_first(vector_store, orchestrator=[AIMessage(content="Two weeks after sowing.")])

    body = chat(client, "When is the first top dressing due?", user_id="farmer-new")

    assert body["status"] == "answered"
    assert body["answer"] == "Two weeks after sowing."


# ---- The limits ------------------------------------------------------------------------------------


def test_never_more_than_two_questions_in_a_row(client, vector_store):
    models = use_ask_first(vector_store, orchestrator=[AIMessage(content="I need the field to check the rain.")])
    thread = chat(client, "Should I spray?", user_id="farmer-new")["thread_id"]
    second = chat(client, "not sure", user_id="farmer-new", thread_id=thread)

    third = chat(client, "I don't know", user_id="farmer-new", thread_id=thread)

    assert second["status"] == "needs_clarification"
    assert third["status"] == "answered"  # the limit is reached: the orchestrator answers instead
    assert MAX_QUESTIONS == 2
    system_prompt = models["orchestrator"].received[0][0].content
    assert "Do not ask another question" in system_prompt


def test_a_field_saved_earlier_in_the_thread_is_not_asked_again(client, vector_store):
    use_ask_first(
        vector_store,
        orchestrator=[
            calls(("save_requirements", REQUIREMENTS)),
            AIMessage(content="Your field is less green."),
            AIMessage(content="Wait for the rain to pass."),
        ],
    )
    thread = chat(client, "Is my Minneriya field stressed?", user_id="farmer-202")["thread_id"]

    body = chat(client, "Should I apply urea this week?", user_id="farmer-202", thread_id=thread)

    assert body["status"] == "answered"


def test_a_new_question_after_a_clarification_starts_fresh(client, vector_store):
    use_ask_first(vector_store, orchestrator=[AIMessage(content="Two weeks after sowing.")])
    thread = chat(client, "Should I spray?", user_id="farmer-new")["thread_id"]
    chat(client, "Minneriya", user_id="farmer-new", thread_id=thread)
    chat(client, "fungicide", user_id="farmer-new", thread_id=thread)  # answered: clarification cleared

    body = chat(client, "Is my field stressed?", user_id="farmer-other")  # another farmer, new thread

    assert body["status"] == "needs_clarification"
    assert body["asking_for"] == "field"
