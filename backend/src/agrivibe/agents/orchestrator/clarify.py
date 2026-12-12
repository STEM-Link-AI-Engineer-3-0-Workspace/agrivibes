"""Case 5, Ask First: one short clarifying question when an important detail is missing.

Runs before the orchestrator's first model call of every turn, so when a detail is missing no specialist
runs and no tokens go to the orchestrator. Two steps, split on purpose:

1. Read (model): a small structured-output call says what kind of question this is, and which field and
   problem the farmer named. Language understanding is the model's job.
2. Decide (code): `missing_details` compares that with what each question type needs (NEEDS), the field
   already saved for this conversation or for this farmer (Case 4), and how many questions were asked
   in a row. The rules are plain code, so they are testable and explainable, and the model cannot talk
   its way past them.

The pending question lives in the thread's state (`clarification`), so it is saved by the checkpointer: with
DATABASE_URL set, a paused conversation survives a restart.
"""

import logging
from typing import Any, Literal, NotRequired, TypedDict

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from agrivibe.agents.orchestrator.memory import load_profile
from agrivibe.core.guardrails import record, redact_phones

logger = logging.getLogger(__name__)

QuestionType = Literal["decision", "field_state", "knowledge", "other"]
Detail = Literal["field", "problem"]

# What each question type needs before a specialist may run. Knowledge questions need nothing:
# FieldOracle answers them from the documents alone.
NEEDS: dict[str, tuple[Detail, ...]] = {
    "decision": ("field", "problem"),
    "field_state": ("field",),
    "knowledge": (),
    "other": (),
}
QUESTIONS: dict[Detail, str] = {
    "field": "Which field is this about?",
    "problem": "What problem are you seeing on the field, or what is the work for? For example leaf blast, pests or yellow leaves.",
}
MAX_QUESTIONS = 2  # never more than two clarifying questions in a row; then answer with what we have

READER_PROMPT = """You read one message from a paddy farmer in Sri Lanka and fill in the schema. You never answer it.

question_type:
- "decision": the farmer asks whether or when to do something on their field (spray, fertilise, irrigate, harvest, sell).
- "field_state": the farmer asks how their field is doing (stress, health, growth, rain on it).
- "knowledge": a general question the documents answer (rates, schedules, varieties, subsidies, deadlines), even when
  it says "my", such as "When is my top dressing due?".
- "other": greetings, thanks, facts about their farm with no question, anything else.

field: the field or place the farmer named (for example "Minneriya" or "SL-PADDY-MINNERIYA"). null when they named none.
"my field" alone is not a field.

problem: what the decision is about, specific enough to act on: a disease, pest or symptom ("leaf blast", "yellow
leaves"), or a task with its purpose ("fertilise", "top dressing", "spray fungicide"). "Spray" alone, without what with
or against what, is NOT specific: null. null when there is no decision.

If the text says the farmer was asked a question and replied, combine the original message and the reply."""


class Reading(BaseModel):
    """What the reader understood from the farmer's message."""

    question_type: QuestionType = Field(description="decision, field_state, knowledge or other")
    field: str | None = Field(default=None, description="The field or place the farmer named, or null")
    problem: str | None = Field(default=None, description="The specific problem or task the decision is about, or null")


class Clarification(TypedDict):
    """A question waiting for the farmer's reply, kept in the thread's state."""

    original: str  # the farmer's message that started it
    field: str | None
    problem: str | None
    asked: int  # questions asked in a row so far
    last_question: str


class AskFirstState(AgentState):
    """The state keys this middleware adds to the orchestrator's state."""

    clarification: NotRequired[Clarification | None]


def waiting_for_reply(state: dict) -> bool:
    """True when this turn ended with a clarifying question: /chat then returns status needs_clarification.

    Read from the pending question and the last message, not stored, so a turn that ended another way
    (a refusal, an error) can never report a stale status.
    """
    pending = state.get("clarification")
    messages = state.get("messages") or []
    return bool(pending and messages and isinstance(messages[-1], AIMessage)
                and messages[-1].text == pending["last_question"])


def missing_details(question_type: str, field: str | None, problem: str | None) -> list[Detail]:
    """The details a question type needs that are still unknown, in the order they are asked."""
    known = {"field": field, "problem": problem}
    return [detail for detail in NEEDS.get(question_type, ()) if not known[detail]]


class AskFirst(AgentMiddleware):
    """Before any specialist runs, asks the farmer one short question when an important detail is missing.

    Args:
        reader: The chat model that reads the farmer's message into a `Reading`.
    """

    state_schema = AskFirstState

    def __init__(self, reader: BaseChatModel):
        super().__init__()
        self.reader = reader.with_structured_output(Reading)

    async def read(self, text: str) -> Reading | None:
        """The reader's understanding of the text, or None when it failed (we then answer without asking)."""
        try:
            reading = await self.reader.ainvoke([("system", READER_PROMPT), ("human", redact_phones(text))])
        except Exception as error:  # noqa: BLE001 - fail open: a broken reader must not block every question
            logger.warning("ask-first reader failed, answering without asking: %s", error)
            record("clarify_unavailable", str(error)[:200])
            return None
        return reading if isinstance(reading, Reading) else None

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state: AskFirstState, runtime) -> dict[str, Any] | None:
        human = [m for m in state["messages"] if isinstance(m, HumanMessage)]
        if not human:
            return None
        message = human[-1].text
        pending = state.get("clarification")
        text = message
        if pending:  # the farmer is replying to our question: read the reply together with the original
            text = (f"{pending['original']}\n\n(The farmer was asked: \"{pending['last_question']}\" "
                    f"and replied: \"{message}\")")
        reading = await self.read(text)
        if reading is None:
            return {"clarification": None}

        field = reading.field or (pending or {}).get("field")
        problem = reading.problem or (pending or {}).get("problem")
        # Case 4 meets Case 5: a field saved in this conversation, or in the farmer's memory, is never asked for.
        saved_field = (state.get("requirements") or {}).get("field_id")
        if not saved_field:
            saved_field = (await load_profile(runtime.store, runtime.context.user_id)).get("field_id")
        missing = missing_details(reading.question_type, field or saved_field, problem)
        asked = pending["asked"] if pending else 0

        if not missing or asked >= MAX_QUESTIONS:
            if missing:
                record("clarification_limit", f"still missing {', '.join(missing)} after {asked} questions")
            return {"clarification": None}

        question = QUESTIONS[missing[0]]
        record("clarification_asked", f"{reading.question_type}: missing {', '.join(missing)}")
        return {
            "messages": [AIMessage(content=question)],
            "clarification": Clarification(
                original=pending["original"] if pending else message,
                field=field, problem=problem, asked=asked + 1, last_question=question,
            ),
            "jump_to": "end",
        }
