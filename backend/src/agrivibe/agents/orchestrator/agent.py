import re
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer

from agrivibe.agents.orchestrator.memory import (
    AgriVibeState,
    FarmerContext,
    remember_the_farm,
)
from agrivibe.agents.orchestrator.prompts import SYSTEM_PROMPT
from agrivibe.agents.orchestrator.tools import (
    classify_question,
    make_field_resolver,
    make_specialist_tools,
    save_requirements,
)
from agrivibe.core.mcp import FieldSat, pick_tools

FIELD_ID_PATTERN = re.compile(
    r"\bSL-[A-Z0-9]+(?:-[A-Z0-9]+)+\b",
    re.IGNORECASE,
)


def extract_field_id(message: str) -> str | None:
    """Extract an explicitly provided FieldSat-style ID from a message."""
    match = FIELD_ID_PATTERN.search(message)
    return match.group(0).upper() if match else None


def has_named_field_location(messages) -> bool:
    """Check whether the latest user message contains a named field location."""
    user_message = next(
        (
            message.content
            for message in reversed(messages)
            if isinstance(message, HumanMessage) and isinstance(message.content, str)
        ),
        "",
    )

    patterns = [
        r"\b[A-Z][a-zA-Z-]*\s+(?:field|farm)\b",
        r"[\u0D80-\u0DFF]+\s+කුඹුර",
    ]

    return any(re.search(pattern, user_message, re.IGNORECASE) for pattern in patterns)


def get_last_tool_name(messages) -> str | None:
    """Resolve the most recent ToolMessage to its originating tool call."""
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]

        if not isinstance(message, ToolMessage):
            continue

        for previous in reversed(messages[:index]):
            if isinstance(previous, AIMessage):
                for tool_call in previous.tool_calls:
                    if tool_call["id"] == message.tool_call_id:
                        return tool_call["name"]

        return message.name

    return None


@wrap_model_call
async def ask_first_middleware(request, handler):
    state = request.state

    question_type = state.get("question_type")
    missing = state.get("missing_information", [])
    messages = request.messages

    last_tool_name = get_last_tool_name(messages)
    findings = state.get("findings") or {}

    def force_tools(calls):
        """Force the specified tool calls without asking the LLM to choose."""
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": name,
                    "args": args,
                    "id": str(uuid4()),
                    "type": "tool_call",
                }
                for name, args in calls
            ],
        )

    user_question = next(
        (
            message.content
            for message in reversed(messages)
            if isinstance(message, HumanMessage) and isinstance(message.content, str)
        ),
        "",
    )

    # 1. Recover an explicitly supplied field ID if classification missed it.
    if missing and "field_id" in missing:
        explicit_field_id = extract_field_id(user_question)

        if explicit_field_id and last_tool_name == "classify_question":
            return force_tools(
                [
                    (
                        "classify_question",
                        {
                            "question_type": question_type,
                            "field_id": explicit_field_id,
                        },
                    )
                ]
            )

        # 2. Resolve a named field location.
        if last_tool_name == "resolve_field":
            return AIMessage(
                content=(
                    "I couldn't uniquely identify your registered field. "
                    "Please provide the registered field name or clarify its location."
                )
            )

        if last_tool_name == "classify_question" and has_named_field_location(messages):
            return force_tools([("resolve_field", {"query": user_question})])

        allowed = {"classify_question"}

    # 3. Ask the farmer for genuinely missing information.
    elif missing:
        clarification_count = state.get("clarification_count", 0)

        if clarification_count >= 2:
            return AIMessage(
                content=(
                    "I still need some information before I can assess this safely: "
                    f"{', '.join(missing)}. Please provide it when you're ready."
                )
            )

        questions = {
            "problem": "What problem are you seeing in the field?",
            "crop": "Which crop are you growing?",
            "timeframe": "When did you first notice this?",
        }

        return AIMessage(
            content=questions.get(
                missing[0],
                "Could you provide a little more information?",
            )
        )

    # 4. Classify a new question.
    elif not question_type:
        allowed = {"classify_question"}

    # 5. Knowledge questions use the Knowledge Agent.
    elif question_type == "knowledge":
        allowed = {"ask_knowledge_agent"}

    # 6. Field-condition questions.
    elif question_type == "field_condition":
        # Save classified requirements before calling specialists.
        if last_tool_name in {"classify_question", "resolve_field"}:
            return force_tools([("save_requirements", {})])

        if "farm_context" not in findings:
            return force_tools(
                [
                    (
                        "ask_farm_context_agent",
                        {"task": user_question},
                    )
                ]
            )

        if "weather" not in findings:
            return force_tools(
                [
                    (
                        "ask_weather_agent",
                        {"task": user_question},
                    )
                ]
            )

        allowed = set()

    # 7. Decision questions require three evidence specialists.
    elif question_type == "decision":
        required_findings = {
            "farm_context",
            "weather",
            "knowledge",
        }

        # Evidence is complete: force the Advisory Agent.
        if required_findings.issubset(findings.keys()):
            return force_tools(
                [
                    (
                        "ask_advisory_agent",
                        {"decision": user_question},
                    )
                ]
            )

        # Save requirements before gathering evidence.
        if last_tool_name in {"classify_question", "resolve_field"}:
            return force_tools([("save_requirements", {})])

        # Gather whichever evidence is still missing.
        calls = []

        if "farm_context" not in findings:
            calls.append(
                (
                    "ask_farm_context_agent",
                    {"task": user_question},
                )
            )

        if "weather" not in findings:
            calls.append(
                (
                    "ask_weather_agent",
                    {"task": user_question},
                )
            )

        if "knowledge" not in findings:
            calls.append(
                (
                    "ask_knowledge_agent",
                    {"question": user_question},
                )
            )

        if calls:
            return force_tools(calls)

        allowed = set()

    else:
        allowed = set()

    filtered_tools = [item for item in (request.tools or []) if item.name in allowed]

    return await handler(request.override(tools=filtered_tools))


def build_orchestrator(
    model: BaseChatModel,
    fieldsat: FieldSat,
    weather_agent,
    farm_context_agent,
    knowledge_agent,
    advisory_agent,
    checkpointer: Checkpointer = None,
    store: BaseStore | None = None,
    guardrails=(),
):
    """Build the orchestrator that coordinates the specialist agents."""

    list_fields_tools = pick_tools(fieldsat.tools, "list_fields")

    if not list_fields_tools:
        raise ValueError("FieldSat list_fields tool is unavailable.")

    field_resolver = make_field_resolver(list_fields_tools[0])

    tools = [
        classify_question,
        field_resolver,
        save_requirements,
        *make_specialist_tools(
            weather_agent,
            farm_context_agent,
            knowledge_agent,
            advisory_agent,
        ),
    ]

    return create_agent(
        model,
        tools=tools,
        system_prompt=fieldsat.prompt(SYSTEM_PROMPT),
        middleware=[
            *guardrails,
            remember_the_farm,
            ask_first_middleware,
        ],
        state_schema=AgriVibeState,
        context_schema=FarmerContext,
        checkpointer=checkpointer,
        store=store,
        name="orchestrator",
    )
