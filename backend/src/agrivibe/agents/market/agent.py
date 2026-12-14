"""The Market Agent (Case 1): made-up paddy prices from the market-mcp server.

MarketSpecialist wraps the agent so that the orchestrator always gets a Finding, and so
that a price can only come from a tool reply: no reply, no price.
"""

import logging

from fastmcp import FastMCP
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage

from agrivibe.agents.market.prompts import SYSTEM_PROMPT
from agrivibe.agents.orchestrator.memory import Finding
from agrivibe.core.mcp import Market, load_market

logger = logging.getLogger(__name__)

UNAVAILABLE = "Price information is unavailable: {reason}. No price can be given."


def build_market_agent(model: BaseChatModel, market: Market, guardrails=()):
    """Builds the Market Agent: the market server's two tools, its instructions, and the guardrails."""
    return create_agent(
        model,
        tools=market.tools,
        system_prompt=market.prompt(SYSTEM_PROMPT),
        middleware=[*guardrails],
        name="market_agent",
    )


def tool_replies(messages: list[BaseMessage]) -> list[dict]:
    """The data of every successful market tool call, exactly as the server sent it.

    Example: [{"variety": "Nadu", "week": "2026-W49", "price": 118, "unit": "LKR per kg", ...}]
    A failed call has status "error" and no structured content, so it is not here.
    """
    return [
        m.artifact["structured_content"]
        for m in messages
        if isinstance(m, ToolMessage) and m.status != "error"
        and isinstance(m.artifact, dict) and m.artifact.get("structured_content")
    ]


def tool_errors(messages: list[BaseMessage]) -> list[str]:
    """What the server said about each failed call, for example "No prices for variety 'Basmati'. Known varieties:
    Nadu, Samba." This is the server's text, not the model's, so it cannot carry an invented price.
    """
    return [m.text[:300] for m in messages if isinstance(m, ToolMessage) and m.status == "error"]


class MarketSpecialist:
    """Runs the Market Agent and turns its run into a Finding. Never raises.

    The market server is optional. If it was down at startup, the agent is built the first
    time the server answers.
    """

    def __init__(self, model: BaseChatModel, url: str | FastMCP, market: Market | None, guardrails=()):
        self.model = model
        self.url = url
        self.guardrails = guardrails
        self.agent = build_market_agent(model, market, guardrails) if market else None

    async def _ready(self) -> bool:
        """Builds the agent if it is missing, trying the server once more. False if still down."""
        if self.agent is None:
            market = await load_market(self.url)
            if market is None:
                return False
            self.agent = build_market_agent(self.model, market, self.guardrails)
        return True

    async def ask(self, task: str) -> Finding:
        """Asks about prices. The finding's data holds the tool replies; empty means no price."""
        if not await self._ready():
            return Finding(summary=UNAVAILABLE.format(reason="the market server cannot be reached"), data={})
        try:
            result = await self.agent.ainvoke({"messages": [{"role": "user", "content": task}]})
        except Exception as error:
            logger.exception("market_agent failed")
            return Finding(summary=UNAVAILABLE.format(reason=f"the market agent failed ({error})"), data={})
        replies = tool_replies(result["messages"])
        if not replies:
            # The guarantee: no successful tool reply, so the model's text is not used. It cannot carry a price.
            # The server's own error text is kept, so the farmer hears why (e.g. which varieties do have prices).
            errors = tool_errors(result["messages"])
            reason = f"the market server said: {' '.join(errors)}" if errors else "no market tool returned a price"
            return Finding(summary=UNAVAILABLE.format(reason=reason), data={})
        return Finding(summary=result["messages"][-1].text, data={"replies": replies})