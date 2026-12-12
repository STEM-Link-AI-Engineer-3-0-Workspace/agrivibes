from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage

from agrivibe.agents.orchestrator.clarify import waiting_for_reply
from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn
from agrivibe.service.memory import MemoryService


def mention_updates(answer: str, updates: list[str]) -> str:
    """Case 4: makes sure the reply tells the farmer what changed in their saved facts.

    The prompt asks the orchestrator to say so; this is the deterministic backstop. When a new value
    does not already appear in the answer, a short note is added.

    Args:
        answer: The reply.
        updates: The changes of this turn, each like "field: OLD → NEW".
    """
    missing = [u for u in updates if u.split("→")[-1].strip().lower() not in answer.lower()]
    if not missing:
        return answer
    return f"{answer}\n\n(I updated your saved details: {'; '.join(missing)}.)"


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """Lists the tools the orchestrator called, in order.

    Args:
        messages: The orchestrator's messages for one turn.

    Returns:
        The tool names. A specialist's own tool calls are not here: they stay inside
        the specialist's run.
    """
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


class ChatService:
    """Runs the farmer's messages through the orchestrator."""

    def __init__(
        self,
        orchestrator,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None,
        tags: list[str] | None = None,
        memory: MemoryService | None = None,
    ):
        """Initializes the service.

        Args:
            orchestrator: The agent built by `build_orchestrator`.
            tracer: A callback handler to trace with, or None. Tests pass a recording one.
            observability: Langfuse, one trace per turn with a known id (Lesson 3). Takes precedence over `tracer`.
            tags: Tags for every trace, for example ["guardrails:on"].
            memory: The farmer memory service (Case 4). Records each farmer's threads so they can be deleted.
        """
        self.orchestrator = orchestrator
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []
        self.memory = memory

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
        if self.memory is not None:
            await self.memory.add_thread(user_id, thread_id)
        result = await self.orchestrator.ainvoke(
            # The empty findings and updates clear the last question's (see merge_findings).
            {"messages": [{"role": "user", "content": message}], "findings": {}, "memory_updates": []},
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)
        updates = result.get("memory_updates") or []
        return ChatResponse(
            message=message,
            user_id=user_id,
            thread_id=thread_id,
            answer=mention_updates(result["messages"][-1].text, updates),
            status="needs_clarification" if waiting_for_reply(result) else "answered",
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=result.get("requirements"),
            findings=result.get("findings") or {},
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
            memory_updates=updates,
        )
