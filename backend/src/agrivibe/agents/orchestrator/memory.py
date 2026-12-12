"""Central memory: what the orchestrator and the specialists share, and for how long.

- Context (`FarmerContext`): who is asking. The app passes it with every run. Agents read it
  and never change it.
- State (`AgriVibeState`): one conversation, saved per thread_id by the checkpointer.
  `messages` belong to the orchestrator alone. `requirements` and `findings` are the shared
  workflow state: specialist tools read the requirements and write their findings.
- Store: what outlives a conversation. Each farmer's profile (field, variety, sowing date),
  under ("farmers", user_id), key "profile". Only facts the farmer stated are saved there
  (Case 4: see remember_farmer_facts in tools.py). With DATABASE_URL set, the store and the
  checkpointer are Postgres tables, so both survive a restart.
"""

from dataclasses import dataclass
from typing import Annotated, Any, NotRequired, TypedDict

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langgraph.store.base import BaseStore


@dataclass
class FarmerContext:
    """Who is asking. Passed with every run."""

    user_id: str


class Requirements(TypedDict):
    """What the orchestrator gathered from the farmer before calling a specialist."""

    field_id: str
    crop: str
    problem: str
    timeframe: str


class Finding(TypedDict):
    """One specialist's report: a summary to read, and the data it is based on."""

    summary: str
    data: dict[str, Any]  # FieldSat's reply, or FieldOracle's found and citations; empty if it failed


class FarmerProfile(TypedDict, total=False):
    """What a farmer told AgriVibe about their farm. Every key is optional: only stated facts are kept."""

    field_id: str  # the FieldSat field ID, or the place name when FieldSat does not know the field
    variety: str  # the rice variety, as the farmer wrote it, for example "BG 300"
    sowing_date: str  # ISO date, for example 2026-10-10


PROFILE_FACTS = ("field_id", "variety", "sowing_date")
FACT_LABELS = {"field_id": "field", "variety": "variety", "sowing_date": "sowing date"}


def profile_namespace(user_id: str) -> tuple[str, str]:
    """Where one farmer's facts live in the store. Everything under it belongs to that farmer only."""
    return ("farmers", user_id)


async def load_profile(store: BaseStore | None, user_id: str) -> FarmerProfile:
    """The farmer's saved facts, or an empty profile when nothing is saved (or there is no store)."""
    if store is None:
        return FarmerProfile()
    item = await store.aget(profile_namespace(user_id), "profile")
    return FarmerProfile(**{k: v for k, v in (item.value if item else {}).items() if k in PROFILE_FACTS})


def describe_profile(profile: FarmerProfile) -> str:
    """The facts in one line, for a prompt or an API reply. Empty when nothing is saved."""
    return "; ".join(f"{FACT_LABELS[k]} {profile[k]}" for k in PROFILE_FACTS if profile.get(k))


def merge_findings(current: dict[str, Finding], update: dict[str, Finding]) -> dict[str, Finding]:
    """Combines the findings that specialists write.

    Specialists called in parallel finish in the same step, each under its own key, so
    their updates are merged instead of one replacing the other. An empty update clears
    the findings: the service sends one with every new message, so the evidence gathered
    for one question never leaks into the next.
    """
    if not update:
        return {}
    return current | update


def merge_updates(current: list[str], update: list[str]) -> list[str]:
    """Collects the memory changes of one turn. Like findings, an empty update clears them for a new message."""
    if not update:
        return []
    return [*current, *update]


class AgriVibeState(AgentState):
    """The orchestrator's state: its messages, plus the shared workflow state."""

    requirements: NotRequired[Requirements]
    findings: Annotated[dict[str, Finding], merge_findings]
    # Case 4: what remember_farmer_facts changed this turn, for example "field: A → B".
    memory_updates: Annotated[list[str], merge_updates]


@dynamic_prompt
async def remember_the_farm(request: ModelRequest[FarmerContext]) -> str:
    """Adds the farmer's saved facts, from the store, to the orchestrator's system prompt.

    This runs before every model call, so a new conversation (even after a restart, with the
    Postgres store) already knows what the farmer said last time. Async, because the Postgres
    store only allows async calls inside the event loop.
    """
    prompt = request.system_prompt or ""
    profile = await load_profile(request.runtime.store, request.runtime.context.user_id)
    facts = describe_profile(profile)
    if not facts:
        return prompt
    return (
        prompt
        + f"\n\nSaved facts this farmer told you before: {facts}. Use them when the farmer does not say "
        "otherwise, and do not ask for them again. Do not mention them unless they matter to the question."
    )
