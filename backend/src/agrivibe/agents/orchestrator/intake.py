"""Case 5 · Ask First: one short question when an important detail is missing.

Before the orchestrator calls any specialist, `AskFirst` reads the farmer's message, works out
what kind of question it is, and checks it has the details that kind of question needs:

    decision     ("Should I spray this week?")         needs a field and a problem
    field_state  ("Is my field stressed?")             needs a field
    knowledge    ("What is the urea rate for Bg 352?") needs nothing
    other        (greetings, thanks, anything else)    needs nothing

A field counts as known when the farmer names one, when this conversation already saved one
(`requirements`), or when the store holds the farmer's saved field. If a detail is missing, the
run ends before the orchestrator's first model call: no specialist runs, and the reply is one
short question. The question and the farmer's answers stay in the thread (checkpointer), so the
next message on the same thread_id continues without re-asking what is already known.

At most MAX_QUESTIONS questions are asked in a row. After that the orchestrator answers with
what it has and says what is missing, instead of asking again.

The classifier is a function, so tests pass a stub and the app passes `llm_classifier(model)`.
"""

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from agrivibe.agents.orchestrator.memory import AgriVibeState, FarmerContext

QuestionType = Literal["knowledge", "field_state", "decision", "other"]
Detail = Literal["field", "problem"]

# What each kind of question needs before a specialist can usefully run.
NEEDS: dict[str, tuple[Detail, ...]] = {
    "decision": ("field", "problem"),
    "field_state": ("field",),
    "knowledge": (),
    "other": (),
}
# One short question per missing detail, asked in this order.
QUESTIONS: dict[Detail, str] = {
    "field": "Which field is this about?",
    "problem": "What is the problem, for example a pest, a disease or a fertiliser you want to apply?",
}
MAX_QUESTIONS = 2


class Intake(BaseModel):
    """What the farmer's messages say, read before any specialist runs."""

    question_type: QuestionType = Field(
        description=(
            "knowledge: a general question about rates, timing, varieties, policies or records "
            "('What is the urea rate for Bg 352?', 'When is the first top dressing due?'). "
            "field_state: how a field is doing now: stress, greenness, rain on it ('Is my field stressed?'). "
            "decision: whether or when to do something on a field: spray, fertilise, harvest, irrigate "
            "('Should I spray this week?'). other: greetings, thanks, anything else."
        )
    )
    field: str | None = Field(
        default=None,
        description=(
            "The field or place the farmer names, as written: a field ID such as SL-PADDY-MINNERIYA, or a "
            "place such as 'Minneriya' or 'Kala Wewa'. null when no field or place is named."
        ),
    )
    problem: str | None = Field(
        default=None,
        description=(
            "For a decision: what it is about. A pest, a disease or a symptom ('leaf blast', 'yellow leaves'), "
            "or the input or task itself ('fungicide', 'urea', 'fertiliser', 'harvest'). A bare verb with "
            "nothing named ('Should I spray?') has no problem: null."
        ),
    )


INTAKE_PROMPT = """You read what a paddy farmer in Sri Lanka wrote to an advisory assistant and fill in \
the Intake form. You do not answer the farmer. When there are several messages, the first is the \
question and the rest are the farmer's answers to follow-up questions, oldest first: read them together. \
Only record what the farmer actually wrote. Never guess a field or a problem."""

Classifier = Callable[[list[str]], Awaitable[Intake]]


def llm_classifier(model: BaseChatModel) -> Classifier:
    """Builds the production classifier: one structured-output call to the chat model."""
    structured = model.with_structured_output(Intake)

    async def classify(messages: list[str]) -> Intake:
        conversation = "\n".join(f"Farmer: {text}" for text in messages)
        return await structured.ainvoke([SystemMessage(INTAKE_PROMPT), HumanMessage(conversation)])

    return classify


def missing_details(intake: Intake, field_known: bool) -> list[Detail]:
    """The details this kind of question needs that are still missing, in asking order."""
    have = {"field": field_known or bool(intake.field), "problem": bool(intake.problem)}
    return [detail for detail in NEEDS[intake.question_type] if not have[detail]]


class AskFirst(AgentMiddleware[AgriVibeState, FarmerContext]):
    """Runs before the orchestrator's first model call and asks for a missing detail."""

    state_schema = AgriVibeState

    def __init__(self, classify: Classifier, max_questions: int = MAX_QUESTIONS):
        super().__init__()
        self.classify = classify
        self.max_questions = max_questions

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AgriVibeState, runtime: Runtime[FarmerContext]) -> dict[str, Any] | None:
        pending = state.get("clarification")
        latest = state["messages"][-1].text
        messages = [*(pending["messages"] if pending else []), latest]
        intake = await self.classify(messages)
        field_known = bool(state.get("requirements")) or await self._has_saved_field(runtime)
        missing = missing_details(intake, field_known)
        asked = pending["asked"] if pending else 0
        if missing and asked < self.max_questions:
            # End the run here: no model call, so no specialist runs. The question is the reply.
            return {
                "messages": [AIMessage(content=QUESTIONS[missing[0]], name="ask_first")],
                "clarification": {"messages": messages, "asked": asked + 1, "waiting_for": missing[0]},
                "stop_asking": False,
                "jump_to": "end",
            }
        # Enough to go on, or the question limit is reached: the orchestrator takes over.
        return {"clarification": None, "stop_asking": bool(missing)}

    @staticmethod
    async def _has_saved_field(runtime: Runtime[FarmerContext]) -> bool:
        store = runtime.store
        if store is None:
            return False
        return await store.aget(("farmers", runtime.context.user_id), "farm") is not None
