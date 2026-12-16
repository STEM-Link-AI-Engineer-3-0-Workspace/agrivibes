from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agrivibe.agents.orchestrator.memory import FarmerContext, format_memory_update_note
from agrivibe.core.guardrails import start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn


class ThreadAccessDeniedError(PermissionError):
    """Raised when an authenticated farmer attempts to access another farmer's thread."""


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

    async def chat(
        self,
        message: str,
        user_id: str,
        thread_id: str | None = None,
        *,
        enforce_thread_ownership: bool = False,
    ) -> ChatResponse:
        """Sends one message to the orchestrator and returns its reply.

        Args:
            message: What the farmer wrote.
            user_id: Who wrote it. Keys the farmer's long-term memory.
            thread_id: The conversation to continue. A new one is started when empty.
            enforce_thread_ownership: When True, verifies any existing checkpoint for `thread_id`
                belongs to `user_id` before loading or modifying it.

        Returns:
            The reply, the tools the orchestrator called for it, and the saved requirements
            and findings.
        """
        if enforce_thread_ownership and thread_id:
            checkpointer = getattr(self.orchestrator, "checkpointer", None)
            if checkpointer is not None:
                checkpoint_tuple = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
                if checkpoint_tuple is not None:
                    owner = (checkpoint_tuple.metadata or {}).get("owner_user_id")
                    if owner != user_id:
                        raise ThreadAccessDeniedError("Access to this conversation thread is forbidden.")

        thread_id = thread_id or str(uuid4())
        trace_id, tracer = None, self.tracer
        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()
        events = start_recording()  # guardrails and tool errors append here during the run
        result = await self.orchestrator.ainvoke(
            # Empty findings and None memory_update clear previous-turn state before the new message runs.
            {"messages": [{"role": "user", "content": message}], "findings": {}, "memory_update": None},
            run_config("chat", thread_id, tracer, user_id, self.tags),
            context=FarmerContext(user_id=user_id),
        )
        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)
        last_message = result["messages"][-1]
        answer = last_message.text
        if isinstance(last_message, ToolMessage):
            # return_direct tools (e.g. ask_advisory_agent) bypass the orchestrator's final reply;
            # prepend a concise farmer-facing note without mutating checkpointed message history.
            ack_note = format_memory_update_note(result.get("memory_update"))
            if ack_note:
                answer = f"{ack_note}\n\n{answer}" if answer else ack_note
        return ChatResponse(
            message=message,
            user_id=user_id,
            thread_id=thread_id,
            answer=answer,
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=result.get("requirements"),
            findings=result.get("findings") or {},
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
        )
