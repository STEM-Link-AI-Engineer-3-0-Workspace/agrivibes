"""The specialists, wrapped as tools. The orchestrator calls an agent the way it calls any tool.

This is LangChain's subagents pattern: each tool runs its specialist with `ainvoke` and
hands back the answer. The tools also connect the specialists to central memory (see
memory.py): they read the saved requirements into the specialist's task and write the
specialist's report to the findings.
"""

import json
import logging
import re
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

FIELD_ID_PATTERN = re.compile(
    r"^SL-[A-Z0-9]+(?:-[A-Z0-9]+)+$",
    re.IGNORECASE,
)


def is_valid_field_id(field_id: str | None) -> bool:
    """Check the format of a registered Sri Lankan FieldSat field ID."""
    return bool(field_id and FIELD_ID_PATTERN.fullmatch(field_id))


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
    return Command(
        update={
            "findings": {name: finding},
            "messages": [ToolMessage(as_text(finding), tool_call_id=runtime.tool_call_id)],
        }
    )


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
        field_id: Registered FieldSat field ID only.
        crop: Crop grown in the field.
        problem: Farmer's question or problem.
        timeframe: Relevant period, such as this week.
    """

    current = runtime.state.get("requirements") or {}

    # Reject informal field names. Preserve an existing valid ID.
    accepted_field_id = field_id if is_valid_field_id(field_id) else current.get("field_id")

    if not is_valid_field_id(accepted_field_id):
        accepted_field_id = None

    requirements = {
        key: value
        for key, value in {
            "field_id": accepted_field_id,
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

    return Command(
        update={
            "requirements": requirements,
            "messages": [
                ToolMessage(
                    f"Saved: {requirements}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )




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
        field_id: Registered FieldSat field ID only.
        crop: Crop explicitly provided by the farmer.
        problem: Farming problem explicitly provided by the farmer.
        timeframe: Relevant period explicitly provided by the farmer.
    """

    requirements = runtime.state.get("requirements") or {}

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

    # Only accept a field ID in the registered ID format.
    accepted_field_id = field_id if is_valid_field_id(field_id) else requirements.get("field_id")

    if not is_valid_field_id(accepted_field_id):
        accepted_field_id = None

    requirements = {
        key: value
        for key, value in {
            "field_id": accepted_field_id,
            "crop": crop or requirements.get("crop"),
            "problem": problem or requirements.get("problem"),
            "timeframe": timeframe or requirements.get("timeframe"),
        }.items()
        if value is not None
    }

    missing = get_missing_information(question_type, requirements)

    # Save requirements as the single source of truth for this workflow.
    if runtime.store is not None and requirements.get("field_id") and requirements.get("crop"):
        runtime.store.put(
            ("farmers", runtime.context.user_id),
            "farm",
            {
                "field_id": requirements["field_id"],
                "crop": requirements["crop"],
            },
        )

    return Command(
        update={
            "requirements": requirements,
            "question_type": question_type,
            "missing_information": missing,
            "clarification_count": (runtime.state.get("clarification_count", 0) + 1 if missing else 0),
            "messages": [
                ToolMessage(
                    f"Question classified as {question_type}. Requirements: {requirements}. Missing: {missing}",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


def _normalise_field_name(value: str) -> set[str]:
    """Return meaningful words for conservative field-name matching."""
    words = set(re.findall(r"[a-z0-9]+", value.casefold()))
    return words - {
        "field",
        "fields",
        "paddy",
        "estate",
        "plains",
        "scheme",
        "basin",
        "system",
    }


def _parse_field_records(result) -> list[dict]:
    """Extract FieldSat field records from MCP text content."""
    records = []
    content = result if isinstance(result, list) else [result]

    for item in content:
        if not isinstance(item, dict):
            continue

        text = item.get("text")
        if not isinstance(text, str):
            continue

        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue

        if isinstance(payload, dict) and isinstance(payload.get("fields"), list):
            records.extend(
                field
                for field in payload["fields"]
                if isinstance(field, dict) and field.get("id") and field.get("name")
            )

    return records


def make_field_resolver(list_fields_tool: BaseTool) -> BaseTool:
    """Create a tool that resolves a farmer's named location to a FieldSat ID."""

    @tool(parse_docstring=True)
    async def resolve_field(
        query: str,
        runtime: ToolRuntime[FarmerContext, AgriVibeState],
    ) -> Command:
        """Resolve a named field location from the farmer's message.

        Args:
            query: The farmer's complete original question containing the field location.
        """
        result = await list_fields_tool.ainvoke({})
        records = _parse_field_records(result)

        query_words = _normalise_field_name(query)

        matches = [
            field
            for field in records
            if _normalise_field_name(field["name"])
            and _normalise_field_name(field["name"]).issubset(query_words)
        ]

        if len(matches) != 1:
            message = (
                "No registered field matched the location."
                if not matches
                else "Multiple registered fields matched. Ask the farmer to clarify."
            )
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            message,
                            tool_call_id=runtime.tool_call_id,
                        )
                    ]
                }
            )

        field = matches[0]
        requirements = {
            **(runtime.state.get("requirements") or {}),
            "field_id": field["id"],
            "crop": field["crop"],
        }

        question_type = runtime.state.get("question_type")
        missing = (
            get_missing_information(question_type, requirements)
            if question_type
            else []
        )

        if runtime.store is not None:
            runtime.store.put(
                ("farmers", runtime.context.user_id),
                "farm",
                {
                    "field_id": field["id"],
                    "crop": field["crop"],
                },
            )

        return Command(
            update={
                "requirements": requirements,
                "missing_information": missing,
                "messages": [
                    ToolMessage(
                        f"Resolved field: {field['name']} ({field['id']}). "
                        f"Crop: {field['crop']}. Missing: {missing}",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
            }
        )

    return resolve_field


def make_specialist_tools(
    weather_agent,
    farm_context_agent,
    knowledge_agent,
    advisory_agent,
) -> list[BaseTool]:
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

    async def ask_fieldsat_agent(
        agent,
        name: str,
        task: str,
        runtime: ToolRuntime[FarmerContext, AgriVibeState],
    ):
        """Runs the Weather or Farm Context Agent on the saved field and saves its report as a finding."""
        requirements = runtime.state.get("requirements")

        if not requirements or not is_valid_field_id(requirements.get("field_id")):
            finding = Finding(
                summary="No field is saved yet. Call list_fields to identify the registered field.",
                data={},
            )
            return save_finding(name, finding, runtime)

        try:
            result = await agent.ainvoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": brief(task, requirements),
                        }
                    ]
                },
                context=FieldContext(field_id=requirements["field_id"]),
            )

            report = result["structured_response"]  # a FieldReport
            finding = Finding(
                summary=report.summary,
                data=report.data or {},
            )

        except Exception as error:
            logger.exception("%s failed", agent.name)
            finding = failed(error)

        return save_finding(name, finding, runtime)

    @tool(parse_docstring=True)
    async def ask_weather_agent(
        task: str,
        runtime: ToolRuntime[FarmerContext, AgriVibeState],
    ) -> Command:
        """Ask the Weather Agent about the rain on the farmer's field: the last 7 days, the last 48 hours and the next 48 hours.

        Use it for the state of a field and for timing field work such as spraying or fertilising.

        Args:
            task: What you need, for example "Rain in the last week and the next 48 hours". The field
                comes from the saved requirements.
        """
        return await ask_fieldsat_agent(
            weather_agent,
            "weather",
            task,
            runtime,
        )

    @tool(parse_docstring=True)
    async def ask_farm_context_agent(
        task: str,
        runtime: ToolRuntime[FarmerContext, AgriVibeState],
    ) -> Command:
        """Ask the Farm Context Agent how healthy the farmer's field looks from the satellite: NDVI trend, uniformity and data quality.

        Use it for questions about the state of a field, such as stress or poor growth.

        Args:
            task: What you need, for example "NDVI trend over the last 14 days". The field comes from
                the saved requirements.
        """
        return await ask_fieldsat_agent(
            farm_context_agent,
            "farm_context",
            task,
            runtime,
        )

    @tool(parse_docstring=True)
    async def ask_knowledge_agent(
        question: str,
        runtime: ToolRuntime[FarmerContext, AgriVibeState],
    ) -> Command:
        """Ask the Agri Knowledge Agent (FieldOracle), which searches cultivation guides, government policies and farm records.

        Use it for rates, varieties, schedules, subsidies and what is recorded about a farm. Its answer
        cites passage ids in brackets.

        Args:
            question: A complete question that makes sense on its own, for example "When is the first
                top dressing due for Bg 300 sown on 2 October 2026?"
        """
        task = brief(
            question,
            runtime.state.get("requirements"),
        )

        try:
            result = await knowledge_agent.ainvoke({"messages": [{"role": "user", "content": task}]})

            answer = result["structured_response"]  # a CitedAnswer

            # Each sentence followed by the passages it cites, and every cited id once, in order.
            text = " ".join(f"{sentence.sentence} [{', '.join(sentence.citations)}]" for sentence in answer.sentences)

            citations = list(
                dict.fromkeys(citation for sentence in answer.sentences for citation in sentence.citations)
            )

            finding = Finding(
                summary=(text if answer.found and text else "The knowledge base does not cover this."),
                data={
                    "found": answer.found,
                    "citations": citations,
                },
            )

        except Exception as error:
            logger.exception("%s failed", knowledge_agent.name)
            finding = failed(error)

        return save_finding("knowledge", finding, runtime)

    # return_direct: the Advisory Agent's answer is the reply. The orchestrator does not reword it.
    @tool(parse_docstring=True, return_direct=True)
    async def ask_advisory_agent(
        decision: str,
        runtime: ToolRuntime[FarmerContext, AgriVibeState],
    ) -> str:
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
            result = await advisory_agent.ainvoke(
                {"messages": [{"role": "user", "content": task}]}
            )
            return result["messages"][-1].text

        except Exception as error:
            logger.exception("%s failed", advisory_agent.name)
            return failed(error)["summary"]

    return [
        ask_weather_agent,
        ask_farm_context_agent,
        ask_knowledge_agent,
        ask_advisory_agent,
    ]
