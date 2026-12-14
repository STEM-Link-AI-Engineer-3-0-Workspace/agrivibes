"""chat names the specialists that failed or timed out, and the prompts tell the model what to do about it."""

from langchain_core.messages import AIMessage

from agrivibe.agents.advisory.prompts import SYSTEM_PROMPT as ADVISORY_PROMPT
from agrivibe.agents.orchestrator.prompts import SYSTEM_PROMPT as ORCHESTRATOR_PROMPT
from agrivibe.service.chatting import missing_specialists
from tests.test_chat import FIELD_STATE, MINNERIYA, REQUIREMENTS, calls, chat, use_orchestrator
from tests.test_timeouts import SLOW_REQUIREMENTS, TIMEOUT_S, slow_weather_turn, stall_every_specialist

WEATHER_FAIL = "SL-PADDY-WEATHER-FAIL"
SAT_FAIL = "SL-PADDY-SAT-FAIL"


def test_missing_is_empty_when_every_specialist_worked(client, vector_store):
    use_orchestrator(vector_store, **FIELD_STATE)

    body = chat(client, "Is my Minneriya field stressed?")

    assert body["missing"] == []


def test_a_timed_out_specialist_is_named(client, vector_store):
    use_orchestrator(vector_store, **slow_weather_turn())

    body = chat(client, "Has it rained on my slow field?")

    assert body["missing"] == ["weather"]


def test_a_failed_tool_is_named(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[
            calls(("save_requirements", {**REQUIREMENTS, "field_id": WEATHER_FAIL})),
            calls(("ask_weather_agent", {"task": "Rain last week"}), ("ask_farm_context_agent", {"task": "NDVI"})),
            AIMessage(content="I could not get the weather. The satellite looks fine."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": WEATHER_FAIL})),
            AIMessage(content="The weather source is unavailable."),
        ],
        farm_context=FIELD_STATE["farm_context"],
    )

    body = chat(client, "How is my field?")

    # Only the specialist whose source failed is named. The one that worked is not.
    assert body["missing"] == ["weather"]
    assert body["findings"]["farm_context"]["data"] != {}


def test_a_specialist_that_raised_is_named(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain last week"})),
            AIMessage(content="The weather data is unavailable right now."),
        ],
        weather=[],  # the scripted model has no replies, so the Weather Agent raises
    )

    assert chat(client, "Has it rained on my Minneriya field?")["missing"] == ["weather"]


def test_two_failures_are_listed_in_name_order(client, vector_store):
    use_orchestrator(
        vector_store,
        timeout_s=TIMEOUT_S,
        orchestrator=[
            calls(("save_requirements", SLOW_REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain"}), ("ask_farm_context_agent", {"task": "NDVI"})),
            AIMessage(content="Both are slow."),
        ],
        weather=[calls(("get_weather_context", {"field_id": SLOW_REQUIREMENTS["field_id"]})), AIMessage(content="x")],
        farm_context=[
            calls(("get_satellite_analysis", {"field_id": SLOW_REQUIREMENTS["field_id"], "comparison_days": 14})),
            AIMessage(content="x"),
        ],
    )

    assert chat(client, "How is my slow field?")["missing"] == ["farm_context", "weather"]


def test_not_covered_by_the_documents_is_not_a_failure(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[
            calls(("ask_knowledge_agent", {"question": "What is the price of seed?"})),
            AIMessage(content="The documents do not cover that."),
        ],
        knowledge=[
            calls(("search_knowledge", {"query": "seed price"})),
            calls(("CitedAnswer", {"found": False, "sentences": []})),
        ],
    )

    body = chat(client, "What is the price of seed?")

    # The search worked and found nothing. That is an answer, not a missing source.
    assert body["findings"]["knowledge"]["data"] == {"found": False, "citations": []}
    assert body["missing"] == []


def test_a_specialist_that_recovered_in_the_same_turn_is_not_reported(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[
            calls(("ask_weather_agent", {"task": "Rain last week"})),  # no saved field yet: fails
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain last week"})),  # now it can run
            AIMessage(content="Heavy rain is coming."),
        ],
        weather=[
            calls(("get_weather_context", {"field_id": MINNERIYA})),
            AIMessage(content="46 mm of rain expected in 48 hours."),
        ],
    )

    body = chat(client, "Has it rained on my Minneriya field?")

    assert body["findings"]["weather"]["data"] != {}
    assert body["missing"] == []


def test_a_new_message_starts_with_an_empty_list(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[
            calls(("save_requirements", REQUIREMENTS)),
            calls(("ask_weather_agent", {"task": "Rain"})),
            AIMessage(content="No weather."),
            AIMessage(content="Hello again."),
        ],
        weather=[],
    )

    first = chat(client, "Rain?")
    second = chat(client, "Thanks", thread_id=first["thread_id"])

    assert first["missing"] == ["weather"]
    assert second["missing"] == []


def test_an_advisory_timeout_is_named(client, vector_store, monkeypatch):
    use_orchestrator(
        vector_store,
        timeout_s=TIMEOUT_S,
        orchestrator=[calls(("ask_advisory_agent", {"decision": "Should I spray this week?"}))],
    )
    stall_every_specialist(monkeypatch)

    assert chat(client, "Should I spray this week?")["missing"] == ["advisory"]


def test_an_advisory_failure_is_named(client, vector_store):
    use_orchestrator(
        vector_store,
        orchestrator=[calls(("ask_advisory_agent", {"decision": "Should I spray this week?"}))],
        advisory=[],  # no replies, so the Advisory Agent raises
    )

    body = chat(client, "Should I spray this week?")

    assert body["missing"] == ["advisory"]
    assert "specialist_failed" in body["guardrails"]


def test_missing_specialists_unit():
    findings = {
        "weather": {"summary": "x", "data": {}},
        "farm_context": {"summary": "x", "data": {"ndvi": 0.5}},
        "knowledge": {"summary": "x", "data": {"found": False, "citations": []}},
    }

    assert missing_specialists(findings, []) == ["weather"]
    assert missing_specialists(findings, [("specialist_timeout", "advisory")]) == ["advisory", "weather"]
    # A timeout event for a specialist that has data now (it recovered) does not count.
    assert missing_specialists(findings, [("specialist_timeout", "farm_context")]) == ["weather"]
    assert missing_specialists({}, []) == []


def test_the_orchestrator_prompt_covers_timeouts():
    assert "did not answer in time" in ORCHESTRATOR_PROMPT
    assert "second time in the same turn" in ORCHESTRATOR_PROMPT
    assert "which information is missing" in ORCHESTRATOR_PROMPT


def test_the_advisory_prompt_covers_timeouts():
    assert "did not answer in time" in ADVISORY_PROMPT