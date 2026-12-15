from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from agrivibe.agents.orchestrator.memory import FarmerContext
from agrivibe.core.guardrails import start_recording
from agrivibe.core.tracing import Observability, run_config
from agrivibe.models.chat import ChatResponse
from agrivibe.service.answering import current_turn
from agrivibe.service.language.translator import (
    detect_language,
    translate_to_english,
    translate_to_sinhala,
)
from agrivibe.service.language.validation import (
    extract_field_ids,
    extract_numbers,
    validate_translation,
)


def tools_called(messages: list[BaseMessage]) -> list[str]:
    """List the tools called by the orchestrator, in order."""
    return [call["name"] for message in messages if isinstance(message, AIMessage) for call in message.tool_calls]


class ChatService:
    """Runs the farmer's messages through the orchestrator."""

    def __init__(
        self,
        orchestrator,
        tracer: BaseCallbackHandler | None = None,
        observability: Observability | None = None,
        tags: list[str] | None = None,
        language_model: BaseChatModel | None = None,
    ):
        self.orchestrator = orchestrator
        self.tracer = tracer
        self.observability = observability
        self.tags = tags or []
        self.language_model = language_model

    async def chat(
        self,
        message: str,
        user_id: str,
        thread_id: str | None = None,
    ) -> ChatResponse:
        """Process a farmer message and return a response."""

        thread_id = thread_id or str(uuid4())

        language = detect_language(message)
        orchestrator_message = message

        # Translate Sinhala input into English before orchestration.
        if language == "si":
            if self.language_model is None:
                raise RuntimeError("A language model is required for Sinhala messages.")

            try:
                orchestrator_message = await translate_to_english(
                    self.language_model,
                    message,
                )
            except ValueError as exc:
                print("INPUT TRANSLATION ERROR:", exc)
                return ChatResponse(
                    message=message,
                    language=language,
                    user_id=user_id,
                    thread_id=thread_id,
                    answer=(
                        "I couldn't reliably translate your message while "
                        "preserving its numbers and field identifiers. "
                        "Please rephrase your question or try again."
                    ),
                    status="needs_clarification",
                    tools_called=[],
                    requirements=None,
                    findings={},
                    trace_id=None,
                    guardrails=[],
                )

        trace_id, tracer = None, self.tracer

        if self.observability is not None:
            trace_id, tracer = self.observability.new_trace()

        events = start_recording()

        result = await self.orchestrator.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": orchestrator_message,
                    }
                ],
                "findings": {},
            },
            run_config(
                "chat",
                thread_id,
                tracer,
                user_id,
                self.tags,
            ),
            context=FarmerContext(user_id=user_id),
        )

        print("\n===== ORCHESTRATOR DEBUG =====")
        print("Question type:", result.get("question_type"))
        print("Requirements:", result.get("requirements"))
        print("Missing information:", result.get("missing_information"))
        print("Findings:", result.get("findings"))

        for msg in result["messages"]:
            print(
                type(msg).__name__,
                "name:",
                getattr(msg, "name", None),
                "tool_calls:",
                getattr(msg, "tool_calls", None),
                "content:",
                str(msg.content)[:500],
            )

        print("===== END DEBUG =====\n")

        english_answer = result["messages"][-1].text
        translation_source = english_answer

        # Ensure original field IDs are included in the translated answer.
        for field_id in extract_field_ids(message):
            if field_id not in translation_source:
                translation_source += f"\n\nField reference: {field_id}."

        answer = english_answer

        # Translate the orchestrator's English answer into Sinhala.
        if language == "si":
            try:
                sinhala_answer = await translate_to_sinhala(
                    self.language_model,
                    translation_source,
                )

                is_valid = validate_translation(
                    translation_source,
                    sinhala_answer,
                )

                if is_valid:
                    answer = sinhala_answer
                else:
                    missing_numbers = extract_numbers(translation_source) - extract_numbers(sinhala_answer)
                    missing_field_ids = extract_field_ids(translation_source) - extract_field_ids(sinhala_answer)

                    print("SINHALA TRANSLATION VALIDATION FAILED")
                    print("Missing numbers:", sorted(missing_numbers))
                    print("Missing field IDs:", sorted(missing_field_ids))

                    answer = (
                        english_answer + "\n\nNote: The Sinhala translation could not "
                        "be verified for all numbers and field IDs. "
                        "Please refer to this English answer."
                    )

            except ValueError as exc:
                print("SINHALA TRANSLATION ERROR:", str(exc))

                answer = (
                    english_answer + "\n\nNote: The Sinhala translation could not "
                    "be verified for all numbers and field IDs. "
                    "Please refer to this English answer."
                )

        if self.observability is not None and trace_id is not None:
            self.observability.record_events(trace_id, events)

        return ChatResponse(
            message=message,
            language=language,
            user_id=user_id,
            thread_id=thread_id,
            answer=answer,
            status=("needs_clarification" if result.get("missing_information") else "answered"),
            tools_called=tools_called(current_turn(result["messages"])),
            requirements=result.get("requirements"),
            findings=result.get("findings") or {},
            trace_id=trace_id,
            guardrails=sorted({name for name, _ in events}),
        )
