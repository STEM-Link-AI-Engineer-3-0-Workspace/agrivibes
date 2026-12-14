from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage

from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn

ADVISORY_FAILURES = {
    "specialist_timeout",
    "specialist_failed"
}

def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Lists the tools the orchestrator called, in order.

    Args:
        messages: The orchestrator's messages for one turn.

    Returns:
        The tool names. A specialist's own tool calls are not here: they stay inside
        the specialist's run.
    """
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]

def missing_specialists(findings: dict, events: list[tuple[str, str]]) -> list[str]:
    """Names the specialists that were asked but gave the farmer no evidence.

    A specialist that failed, timed out or could not run leaves a finding with empty data. That one
    rule covers them all, so a new kind of failure needs no change here. A specialist that searched and
    found nothing (knowledge: "not covered") still has data, so it is not missing.

    The Advisory Agent has no finding: its answer is the reply. Its failures are events instead.

    Args:
        findings: The turn's findings, by specialist name.
        events: The turn's guardrail events, as (name, detail) pairs.

    Returns:
        The names, sorted, so the same failure always reads the same.
    """
    names = {name for name, finding in findings.items() if not finding["data"]}
    names |= {detail for name, detail in events if name in ADVISORY_FAILURES and detail == "advisory"}
    return sorted(names)

class ChatService:
    """Runs the farmer's messages through the orchestrator."""

    def __init__(
        self,
        orchestrator,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None,
        tags: list[str] | None = None,
    ):
        """Initializes the service.

        Args:
            orchestrator: The agent built by `build_orchestrator`.
            tracer: A callback handler to trace with, or None. Tests pass a recording one.
            observability: Langfuse, one trace per turn with a known id (Lesson 3). Takes precedence over `tracer`.
            tags: Tags for every trace, for example ["guardrails:on"].
        """
        self.orchestrator = orchestrator
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []

    async def chat(self, message: str, user_id: str, thread_id: str | None = None) -> ChatResponse:
        """Sends one message to the orchestrator and returns its reply.

        Args:
            message: What the farmer wrote.
            user_id: Who wrote it. Keys the farmer's long-term memory.
            thread_id: The conversation to continue. A new one is started when empty.

        Returns:
            The reply, the tools the orchestrator called for it, and the saved requirements
            and findings.
        """
        thread_id = thread_id or str(uuid4())
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()
        events = start_recording()  # guardrails and tool errors append here during the run
        result = await self.orchestrator.ainvoke(
            # The empty findings clear the last question's evidence (see merge_findings).
            {"messages": [{"role": "user", "content": message}], "findings": {}},
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)
        findings = result.get("findings") or {}
        return ChatResponse(
            message=message,
            user_id=user_id,
            thread_id=thread_id,
            answer=result["messages"][-1].text,
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=result.get("requirements"),
            findings=findings,
            missing=missing_specialists(findings, events),
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
        )
