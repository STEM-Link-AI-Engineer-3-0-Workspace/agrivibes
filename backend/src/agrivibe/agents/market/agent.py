import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.tools import BaseTool
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage

from agrivibe.core.mcp import MARKET_TOOL_NAMES, pick_tools

logger = logging.getLogger(__name__)
SYSTEM_PROMPT = """You are AgriVibe's Market Agent. Look up paddy prices using your Market MCP tools.
Use get_market_price with the requested variety and the exact Monday date (YYYY-MM-DD).
For a request about last week, pass "last week" as week_start so it can be resolved in Sri Lanka time.
Use get_guaranteed_price for a guaranteed price for the requested variety.
Do not guess the variety, substitute another week, or invent a price.
If the variety is unknown, make no price lookup. These tools provide no price forecasts.
Prices are synthetic demo data. Say when a lookup is unavailable and keep the tool's reason.
Return the lookup results without making a recommendation."""

UNAVAILABLE = "Market price information is unavailable."


def price_summary(tool_name: str, data: dict) -> str | None:
    """Format the finding from the MCP payload, without using model-generated prices."""
    if data.get("status") == "unavailable":
        reason = data.get("reason")
        return f"{UNAVAILABLE} {reason}" if isinstance(reason, str) and reason else UNAVAILABLE

    price_key = tool_name.removeprefix("get_")
    text_keys = ["variety", "currency", "unit"]
    if price_key == "market_price":
        text_keys.append("week_start")
    if (
        data.get("is_synthetic") is not True
        or type(data.get(price_key)) is not int
        or any(not isinstance(data.get(key), str) or not data[key] for key in text_keys)
    ):
        return None

    label = "Market price" if price_key == "market_price" else "Guaranteed price"
    week = f" for the week starting {data['week_start']}" if price_key == "market_price" else ""
    return (
        f"{label} for {data['variety']}{week}: "
        f"{data[price_key]} {data['currency']}/{data['unit']} (synthetic demo data)."
    )


class MarketReport(AgentMiddleware):
    """Keep the MCP results as evidence and render a grounded price summary."""

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        week_start = call["args"].get("week_start")
        if call["name"] == "get_market_price" and isinstance(week_start, str) and week_start.strip().lower() == "last week":
            today = datetime.now(ZoneInfo("Asia/Colombo")).date()
            monday = today - timedelta(days=today.weekday() + 7)
            args = {**call["args"], "week_start": monday.isoformat()}
            request = request.override(tool_call={**call, "args": args})
        try:
            return await handler(request)
        except Exception as error:
            logger.warning("Market MCP tool %s failed (%s).", call["name"], type(error).__name__)
            return ToolMessage(UNAVAILABLE, tool_call_id=call["id"], name=call["name"], status="error")

    def after_agent(self, state: AgentState, runtime) -> dict:
        summaries = []
        lookups = []
        for message in state["messages"]:
            if not isinstance(message, ToolMessage) or message.name not in MARKET_TOOL_NAMES:
                continue
            artifact = message.artifact
            payload = artifact.get("structured_content") if isinstance(artifact, dict) else None
            if message.status == "error" or not isinstance(payload, dict):
                summaries.append(UNAVAILABLE)
                continue

            summary = price_summary(message.name, payload)
            summaries.append(summary or UNAVAILABLE)
            if summary is not None:
                lookups.append(payload)

        return {"structured_response": {
            "summary": " ".join(summaries) or UNAVAILABLE,
            "data": {"lookups": lookups} if lookups else {},
        }}


def build_market_agent(model: BaseChatModel, tools: list[BaseTool], guardrails=()):
    """Build the Market Agent when both startup-discovered tools are available."""
    if not tools:
        return None
    return create_agent(
        model,
        tools=pick_tools(tools, *MARKET_TOOL_NAMES),
        system_prompt=SYSTEM_PROMPT,
        middleware=[*guardrails, MarketReport()],
        name="market_agent",
    )
