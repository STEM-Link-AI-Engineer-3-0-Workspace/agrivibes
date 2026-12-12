from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from langchain_core.messages import AIMessage, ToolMessage

from agrivibe.agents.orchestrator.memory import AgriVibeState, FarmerContext, remember_the_farm
from agrivibe.agents.orchestrator.prompts import SYSTEM_PROMPT
from agrivibe.core.mcp import FieldSat, pick_tools
from agrivibe.agents.orchestrator.tools import (
    classify_question,
    make_specialist_tools,
    save_requirements,
)
from langchain.agents.middleware import wrap_model_call



@wrap_model_call
async def ask_first_middleware(request, handler):
    state = request.state

    question_type = state.get("question_type")
    missing = state.get("missing_information", [])
    messages = request.messages

    # A classifier/tool has just run and requirements are still missing.
    # Return a clarification without calling the LLM or any specialist.
    if missing and messages and isinstance(messages[-1], ToolMessage):
        clarification_count = state.get("clarification_count", 0)

        if clarification_count >= 2:
            return AIMessage(
                content=(
                    "I still need some information before I can assess this safely: "
                    f"{', '.join(missing)}. Please provide it when you're ready."
                )
            )

        questions = {
            "field_id": "Which field is this about?",
            "problem": "What problem are you seeing in the field?",
            "crop": "Which crop are you growing?",
            "timeframe": "When did you first notice this?",
        }

        question = questions.get(missing[0], "Could you provide a little more information?")
        return AIMessage(content=question)

    tools = request.tools or []
    findings = state.get("findings") or {}

    if not question_type:
        allowed = {"classify_question"}

    elif missing:
        allowed = {"classify_question", "list_fields"}

    elif question_type == "knowledge":
        allowed = {"ask_knowledge_agent"}

    elif question_type == "field_condition":
        allowed = {"ask_farm_context_agent", "ask_weather_agent"}

    elif question_type == "decision":
        required_findings = {"farm_context", "weather", "knowledge"}

        if required_findings.issubset(findings.keys()):
            allowed = {"ask_advisory_agent"}
        else:
            allowed = {
                "classify_question",
                "save_requirements",
                "list_fields",
            }

            if "farm_context" not in findings:
                allowed.add("ask_farm_context_agent")

            if "weather" not in findings:
                allowed.add("ask_weather_agent")

            if "knowledge" not in findings:
                allowed.add("ask_knowledge_agent")

    else:
        allowed = set()

    filtered_tools = [
        tool for tool in tools
        if tool.name in allowed
    ]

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
    """Builds the orchestrator: the one agent the farmer talks to.

    It works out what the farmer needs and calls the specialists as tools. Only the
    orchestrator keeps the conversation; every specialist starts fresh on each call.

    Args:
        model: The chat model that decides which specialists to call and writes the reply.
        fieldsat: The FieldSat server's tools and instructions. The orchestrator keeps list_fields,
            to find the farmer's field, and its prompt ends with the server's instructions.
        weather_agent: Built by build_weather_agent.
        farm_context_agent: Built by build_farm_context_agent.
        knowledge_agent: Built by build_fieldoracle_agent, without a checkpointer.
        advisory_agent: Built by build_advisory_agent.
        checkpointer: Saves each thread's state (messages, requirements, findings), so the
            farmer can ask follow-up questions.
        store: Long-term memory shared by every thread. Holds each farmer's saved field.
        guardrails: Middleware that runs before the rest (Lesson 3): moderation, PII redaction, call limits.

    Returns:
        A compiled agent graph. Run it with `ainvoke`, a `thread_id` and a `FarmerContext`.
    """
    tools = [
        classify_question,
        *pick_tools(fieldsat.tools, "list_fields"),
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
        middleware=[*guardrails, remember_the_farm, ask_first_middleware],
        state_schema=AgriVibeState,
        context_schema=FarmerContext,
        checkpointer=checkpointer,
        store=store,
        name="orchestrator",
    )
