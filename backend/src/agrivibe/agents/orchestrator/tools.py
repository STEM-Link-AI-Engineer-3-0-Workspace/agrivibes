"""The specialists, wrapped as tools. The orchestrator calls an agent the way it calls any tool.

This is LangChain's subagents pattern: each tool runs its specialist with `ainvoke` and
hands back the answer. The tools also connect the specialists to central memory (see
memory.py): they read the saved requirements into the specialist's task and write the
specialist's report to the findings.
"""

import json
import logging
from typing import Literal

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langgraph.types import Command

from agrivibe.agents.fieldsat import FieldContext
from agrivibe.agents.orchestrator.memory import (
    AgriVibeState,
    FarmerContext,
    Finding,
    Requirements,
    get_missing_information,
)

logger = logging.getLogger(__name__)


def brief(task: str, requirements: Requirements | None) -> str:
    """Adds available requirements to the specialist's task."""

    if not requirements:
        return task

    details = []

    field_id = requirements.get("field_id")
    crop = requirements.get("crop")

    if field_id:
        field = f"Field: {field_id}"
        if crop:
            field += f" ({crop})"
        details.append(field)
    elif crop:
        details.append(f"Crop: {crop}")

    if problem := requirements.get("problem"):
        details.append(f"Farmer's problem: {problem}")

    if timeframe := requirements.get("timeframe"):
        details.append(f"Time frame: {timeframe}")

    return "\n".join(details) + f"\n\n{task}" if details else task


def as_text(finding: Finding) -> str:
    """Writes a finding for a model to read: the summary, then the data as JSON."""
    if not finding["data"]:
        return finding["summary"]
    return f"{finding['summary']}\nData: {json.dumps(finding['data'])}"


def failed(error: Exception) -> Finding:
    """The finding for a specialist that raised, so one broken specialist does not end the whole answer."""
    return Finding(summary=f"This agent failed and returned nothing ({error}).", data={})


def save_finding(name: str, finding: Finding, runtime: ToolRuntime) -> Command:
    """Writes a specialist's finding to central memory and hands it to the orchestrator.

    A tool that updates state returns a Command instead of a string. The Command must
    include the ToolMessage the orchestrator reads as the tool's result.
    """
    return Command(update={
        "findings": {name: finding},
        "messages": [ToolMessage(as_text(finding), tool_call_id=runtime.tool_call_id)],
    })


@tool(parse_docstring=True)
def save_requirements(
    runtime: ToolRuntime[FarmerContext, AgriVibeState],
    field_id: str | None = None,
    crop: str | None = None,
    problem: str | None = None,
    timeframe: str | None = None,
) -> Command:
    """Save or update the farmer's requirements.

    Args:
        field_id: Field ID provided by the farmer.
        crop: Crop grown in the field.
        problem: Farmer's question or problem.
        timeframe: Relevant period, such as this week.
    """

    current = runtime.state.get("requirements") or {}

    requirements = {
        key: value
        for key, value in {
            "field_id": field_id or current.get("field_id"),
            "crop": crop or current.get("crop"),
            "problem": problem or current.get("problem"),
            "timeframe": timeframe or current.get("timeframe"),
        }.items()
        if value is not None
    }

    if runtime.store is not None and requirements.get("field_id") and requirements.get("crop"):
        runtime.store.put(
            ("farmers", runtime.context.user_id),
            "farm",
            {
                "field_id": requirements["field_id"],
                "crop": requirements["crop"],
            },
        )

    return Command(update={
        "requirements": requirements,
        "messages": [
            ToolMessage(
                f"Saved: {requirements}",
                tool_call_id=runtime.tool_call_id,
            )
        ],
    })



@tool(parse_docstring=True)
def classify_question(
    question_type: Literal["knowledge", "field_condition", "decision"],
    runtime: ToolRuntime[FarmerContext, AgriVibeState],
    field_id: str | None = None,
    crop: str | None = None,
    problem: str | None = None,
    timeframe: str | None = None,
) -> Command:
    """Classify the question and capture explicitly provided requirements.

    Args:
        question_type: The question category.
        field_id: Field ID or field name explicitly provided by the farmer.
        crop: Crop explicitly provided by the farmer.
        problem: Farming problem explicitly provided by the farmer.
        timeframe: Relevant period explicitly provided by the farmer.
    """
    requirements = runtime.state.get("requirements") or {}

    # Load previously saved farm information.
    if runtime.store is not None:
        saved = runtime.store.get(
            ("farmers", runtime.context.user_id),
            "farm",
        )
        if saved is not None:
            requirements = {
                **saved.value,
                **requirements,
            }

    # Merge information explicitly supplied in this question.
    requirements = {
        key: value
        for key, value in {
            "field_id": field_id or requirements.get("field_id"),
            "crop": crop or requirements.get("crop"),
            "problem": problem or requirements.get("problem"),
            "timeframe": timeframe or requirements.get("timeframe"),
        }.items()
        if value is not None
    }

    missing = get_missing_information(question_type, requirements)

    return Command(
        update={
            "requirements": requirements,
            "question_type": question_type,
            "missing_information": missing,
            "clarification_count": (
                runtime.state.get("clarification_count", 0) + 1
                if missing
                else 0
            ),
            "messages": [
                ToolMessage(
                    f"Question classified as {question_type}. Missing: {missing}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


def make_specialist_tools(weather_agent, farm_context_agent, knowledge_agent, advisory_agent) -> list[BaseTool]:
    """Wraps each specialist agent as a tool for the orchestrator.

    The docstrings below are what the orchestrator reads when it decides whom to call.
    Each specialist starts with an empty conversation: it sees the task, not the chat
    with the farmer.

    Args:
        weather_agent: Built by build_weather_agent.
        farm_context_agent: Built by build_farm_context_agent.
        knowledge_agent: Built by build_fieldoracle_agent, without a checkpointer.
        advisory_agent: Built by build_advisory_agent.

    Returns:
        ask_weather_agent, ask_farm_context_agent, ask_knowledge_agent and ask_advisory_agent.
    """

    async def ask_fieldsat_agent(agent, name: str, task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]):
        """Runs the Weather or Farm Context Agent on the saved field and saves its report as a finding."""
        requirements = runtime.state.get("requirements")
        if not requirements:
            finding = Finding(summary="No field is saved yet. Call save_requirements first.", data={})
            return save_finding(name, finding, runtime)
        try:
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": brief(task, requirements)}]},
                context=FieldContext(field_id=requirements["field_id"]),
            )
            report = result["structured_response"]  # a FieldReport
            finding = Finding(summary=report.summary, data=report.data or {})
        except Exception as error:
            logger.exception("%s failed", agent.name)
            finding = failed(error)
        return save_finding(name, finding, runtime)

    @tool(parse_docstring=True)
    async def ask_weather_agent(task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Weather Agent about the rain on the farmer's field: the last 7 days, the last 48 hours and the next 48 hours.

        Use it for the state of a field and for timing field work such as spraying or fertilising.

        Args:
            task: What you need, for example "Rain in the last week and the next 48 hours". The field
                comes from the saved requirements.
        """
        return await ask_fieldsat_agent(weather_agent, "weather", task, runtime)

    @tool(parse_docstring=True)
    async def ask_farm_context_agent(task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Farm Context Agent how healthy the farmer's field looks from the satellite: NDVI trend, uniformity and data quality.

        Use it for questions about the state of a field, such as stress or poor growth.

        Args:
            task: What you need, for example "NDVI trend over the last 14 days". The field comes from
                the saved requirements.
        """
        return await ask_fieldsat_agent(farm_context_agent, "farm_context", task, runtime)

    @tool(parse_docstring=True)
    async def ask_knowledge_agent(question: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> Command:
        """Ask the Agri Knowledge Agent (FieldOracle), which searches cultivation guides, government policies and farm records.

        Use it for rates, varieties, schedules, subsidies and what is recorded about a farm. Its answer
        cites passage ids in brackets.

        Args:
            question: A complete question that makes sense on its own, for example "When is the first
                top dressing due for Bg 300 sown on 2 October 2026?"
        """
        task = brief(question, runtime.state.get("requirements"))
        try:
            result = await knowledge_agent.ainvoke({"messages": [{"role": "user", "content": task}]})
            answer = result["structured_response"]  # a CitedAnswer
            # Each sentence followed by the passages it cites, and every cited id once, in order.
            text = " ".join(f"{s.sentence} [{', '.join(s.citations)}]" for s in answer.sentences)
            citations = list(dict.fromkeys(c for s in answer.sentences for c in s.citations))
            finding = Finding(
                summary=text if answer.found and text else "The knowledge base does not cover this.",
                data={"found": answer.found, "citations": citations},
            )
        except Exception as error:
            logger.exception("%s failed", knowledge_agent.name)
            finding = failed(error)
        return save_finding("knowledge", finding, runtime)

    # return_direct: the Advisory Agent's answer is the reply. The orchestrator does not reword it.
    @tool(parse_docstring=True, return_direct=True)
    async def ask_advisory_agent(decision: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> str:
        """Ask the Advisory Agent for the final recommendation on a decision, such as whether to spray or fertilise this week.

        Call it last and on its own, after the specialists the decision needs. It reads their findings
        from central memory, and its answer goes straight to the farmer.

        Args:
            decision: The decision in one sentence, for example "Should the farmer spray fungicide this week?"
        """
        # The Advisory Agent has no tools: every finding in central memory goes into its message.
        findings = runtime.state.get("findings") or {}
        evidence = "\n\n".join(f"{name}:\n{as_text(finding)}" for name, finding in findings.items())
        task = brief(
            f"Decision to make: {decision}\n\nEvidence:\n{evidence or 'None. No specialist was asked.'}",
            runtime.state.get("requirements"),
        )
        try:
            result = await advisory_agent.ainvoke({"messages": [{"role": "user", "content": task}]})
            return result["messages"][-1].text
        except Exception as error:
            logger.exception("%s failed", advisory_agent.name)
            return failed(error)["summary"]

    return [ask_weather_agent, ask_farm_context_agent, ask_knowledge_agent, ask_advisory_agent]
