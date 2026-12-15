import asyncio
import json
import logging

from langchain.messages import ToolMessage
from langchain.tools import BaseTool, ToolRuntime, tool
from langgraph.types import Command

from agrivibe.agents.fieldsat import FieldContext
from agrivibe.agents.orchestrator.memory import AgriVibeState, FarmerContext, Finding, Requirements
from agrivibe.config import Settings
from agrivibe.core.tool_cache import ReadOnlyToolCache

logger = logging.getLogger(__name__)


def brief(task: str, requirements: Requirements | None) -> str:
    """Puts the saved requirements above the task, so every specialist works on the same field."""
    if not requirements:
        return task
    return (
        f"Field: {requirements['field_id']} ({requirements['crop']})\n"
        f"Farmer's problem: {requirements['problem']}\n"
        f"Time frame: {requirements['timeframe']}\n\n"
        f"{task}"
    )


def as_text(finding: Finding) -> str:
    """Writes a finding for a model to read: the summary, then the data as JSON."""
    if not finding["data"]:
        return finding["summary"]
    return f"{finding['summary']}\nData: {json.dumps(finding['data'])}"


def failed(error: Exception) -> Finding:
    """The finding for a specialist that raised, so one broken specialist does not end the whole answer."""
    return Finding(summary=f"This agent failed and returned nothing ({error}).", data={})


def timed_out(specialist_name: str, timeout_s: float) -> Finding:
    """Fallback finding when a specialist exceeds `specialist_timeout_s`."""
    return Finding(
        summary=f"{specialist_name} timed out after {timeout_s:.1f}s; partial evidence may be used.",
        data={"error": "timeout", "timeout_s": timeout_s},
    )


def save_finding(name: str, finding: Finding, runtime: ToolRuntime) -> Command:
    """Writes a specialist's finding to central memory and hands it to the orchestrator."""
    return Command(
        update={
            "findings": {name: finding},
            "messages": [ToolMessage(as_text(finding), tool_call_id=runtime.tool_call_id)],
        }
    )


@tool(parse_docstring=True)
def save_requirements(
    field_id: str, crop: str, problem: str, timeframe: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]
) -> Command:
    """Save what the farmer needs. Call it once you know the field, before you ask a specialist about it.

    Args:
        field_id: The field's ID, exactly as FieldSat gives it, for example SL-PADDY-MINNERIYA.
        crop: The crop on the field, for example paddy.
        problem: The farmer's question or problem, in a few words.
        timeframe: The period it is about, for example "this week". Use "now" if the farmer gave none.
    """
    requirements = Requirements(field_id=field_id, crop=crop, problem=problem, timeframe=timeframe)
    if runtime.store is not None:
        runtime.store.put(("farmers", runtime.context.user_id), "farm", {"field_id": field_id, "crop": crop})
    return Command(
        update={
            "requirements": requirements,
            "messages": [ToolMessage(f"Saved: {requirements}", tool_call_id=runtime.tool_call_id)],
        }
    )


def make_specialist_tools(
    weather_agent,
    farm_context_agent,
    knowledge_agent,
    advisory_agent,
    settings: Settings | None = None,
    cache: ReadOnlyToolCache | None = None,
) -> list[BaseTool]:
    """Wraps each specialist agent as a tool with timeout and read-only caching."""
    cfg = settings or Settings()
    timeout_s = cfg.specialist_timeout_s
    tool_cache = cache if cache is not None else ReadOnlyToolCache(ttl_s=cfg.tool_cache_ttl_s)

    def _is_failed_finding(finding: Finding) -> bool:
        data = finding.get("data") or {}
        if data.get("error"):
            return True
        summary = (finding.get("summary") or "").lower()
        return "timed out" in summary or "failed and returned nothing" in summary

    async def ask_fieldsat_agent(agent, name: str, task: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]):
        requirements = runtime.state.get("requirements")
        if not requirements:
            finding = Finding(summary="No field is saved yet. Call save_requirements first.", data={})
            return save_finding(name, finding, runtime)

        cache_key = ReadOnlyToolCache.make_key(
            f"specialist:{name}",
            {"field_id": requirements["field_id"], "timeframe": requirements["timeframe"], "task": task},
        )

        async def _invoke() -> Finding:
            result = await asyncio.wait_for(
                agent.ainvoke(
                    {"messages": [{"role": "user", "content": brief(task, requirements)}]},
                    context=FieldContext(field_id=requirements["field_id"]),
                ),
                timeout=timeout_s,
            )
            report = result["structured_response"]
            return Finding(summary=report.summary, data=report.data or {})

        try:
            finding = await tool_cache.get_or_run(cache_key, _invoke, is_failure=_is_failed_finding)
        except TimeoutError:
            logger.warning("%s timed out after %.2fs", agent.name, timeout_s)
            finding = timed_out(name, timeout_s)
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
        reqs = runtime.state.get("requirements")
        task = brief(question, reqs)
        cache_key = ReadOnlyToolCache.make_key("specialist:knowledge", {"task": task})

        async def _invoke() -> Finding:
            result = await asyncio.wait_for(
                knowledge_agent.ainvoke({"messages": [{"role": "user", "content": task}]}),
                timeout=timeout_s,
            )
            answer = result["structured_response"]
            text = " ".join(f"{s.sentence} [{', '.join(s.citations)}]" for s in answer.sentences)
            citations = list(dict.fromkeys(c for s in answer.sentences for c in s.citations))
            return Finding(
                summary=text if answer.found and text else "The knowledge base does not cover this.",
                data={"found": answer.found, "citations": citations},
            )

        try:
            finding = await tool_cache.get_or_run(cache_key, _invoke, is_failure=_is_failed_finding)
        except TimeoutError:
            logger.warning("%s timed out after %.2fs", knowledge_agent.name, timeout_s)
            finding = timed_out("knowledge", timeout_s)
        except Exception as error:
            logger.exception("%s failed", knowledge_agent.name)
            finding = failed(error)
        return save_finding("knowledge", finding, runtime)

    @tool(parse_docstring=True, return_direct=True)
    async def ask_advisory_agent(decision: str, runtime: ToolRuntime[FarmerContext, AgriVibeState]) -> str:
        """Ask the Advisory Agent for the final recommendation on a decision, such as whether to spray or fertilise this week.

        Call it last and on its own, after the specialists the decision needs. It reads their findings
        from central memory, and its answer goes straight to the farmer.

        Args:
            decision: The decision in one sentence, for example "Should the farmer spray fungicide this week?"
        """
        findings = runtime.state.get("findings") or {}
        evidence = "\n\n".join(f"{name}:\n{as_text(finding)}" for name, finding in findings.items())
        task = brief(
            f"Decision to make: {decision}\n\nEvidence:\n{evidence or 'None. No specialist was asked.'}",
            runtime.state.get("requirements"),
        )
        try:
            result = await asyncio.wait_for(
                advisory_agent.ainvoke({"messages": [{"role": "user", "content": task}]}),
                timeout=timeout_s,
            )
            return result["messages"][-1].text
        except TimeoutError:
            logger.warning("%s timed out after %.2fs", advisory_agent.name, timeout_s)
            return f"Advisory response timed out after {timeout_s:.1f}s. Please check available findings or try again."
        except Exception as error:
            logger.exception("%s failed", advisory_agent.name)
            return failed(error)["summary"]

    return [ask_weather_agent, ask_farm_context_agent, ask_knowledge_agent, ask_advisory_agent]
