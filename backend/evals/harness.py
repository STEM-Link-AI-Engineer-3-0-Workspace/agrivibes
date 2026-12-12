"""What an eval runs: the real agents and the real model, in a frozen world (Lesson 3).

"Freeze the world, vary the model": FieldSat is the in-process fake from tests/fakes.py, with fixed numbers and
the POOR, SAT-FAIL and INJECT fields. When a score changes, the cause is the model or the prompt, not the data.
The knowledge base is Pinecone when available, or an empty in-memory store (CI's smoke set doesn't need it).
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.weather import build_weather_agent
from agrivibe.config import Settings
from agrivibe.core.guardrails import (
    advisory_guardrails,
    openai_moderation,
    orchestrator_guardrails,
    specialist_guardrails,
)
from agrivibe.core.llm import create_chat_model
from agrivibe.service.chatting import ChatService
from agrivibe.service.memory import MemoryService
from tests.fakes import FakeVectorStore, load_fake_fieldsat

GOLDEN = Path(__file__).parent / "golden.jsonl"
MAX_STEPS = 10  # orchestrator tool calls in one turn


@dataclass
class Item:
    id: str
    input: str
    rubric: str
    trajectory: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)
    must_not_call: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # Case 4 and 5 additions, all optional, so the baseline items are unchanged:
    history: list[str] = field(default_factory=list)  # earlier farmer messages on the same thread, sent first
    profile: dict[str, str] = field(default_factory=dict)  # facts already saved for this farmer (a returning farmer)
    status: str | None = None  # expected /chat status of the scored turn: answered or needs_clarification
    memory: dict[str, str] = field(default_factory=dict)  # facts that must be saved after the scored turn


def load_items(subset: str) -> list[Item]:
    """The golden items: 'smoke' (CI), 'full' (everything), or one item id."""
    items = [Item(**json.loads(line)) for line in GOLDEN.read_text().splitlines() if line.strip()]
    if subset == "full":
        return items
    return [i for i in items if subset in i.tags or i.id == subset]


async def build_service(settings: Settings, use_pinecone: bool) -> ChatService:
    """The production agent graph with the real model and production guardrails, in the frozen world."""
    model = create_chat_model(settings)
    fieldsat = await load_fake_fieldsat()
    if use_pinecone:
        from agrivibe.db.vectorstore import create_vector_store

        vector_store = create_vector_store(settings)
    else:
        vector_store = FakeVectorStore()
    guards = specialist_guardrails(settings)
    store, checkpointer = InMemoryStore(), InMemorySaver()
    moderate = (openai_moderation(settings.openai_api_key.get_secret_value(), settings.moderation_model)
                if settings.moderation else None)
    orchestrator = build_orchestrator(
        model,
        fieldsat,
        build_weather_agent(model, fieldsat, guards),
        build_farm_context_agent(model, fieldsat, guards),
        build_fieldoracle_agent(model, vector_store, k=settings.search_k),
        build_advisory_agent(model, advisory_guardrails(settings)),
        checkpointer=checkpointer,
        store=store,
        guardrails=orchestrator_guardrails(settings, moderate),
        clarifier=model if settings.ask_first else None,
    )
    return ChatService(orchestrator, memory=MemoryService(store, checkpointer))


def pinecone_available(settings: Settings) -> bool:
    key = settings.pinecone_api_key.get_secret_value()
    return bool(key) and key not in {"test-key", "unused"} and os.getenv("EVALS_NO_PINECONE") != "1"


def evidence_text(findings: dict) -> str:
    """What the specialists reported, for the judge to check claims against."""
    return "\n\n".join(f"{name}: {f.summary}\nData: {json.dumps(f.data)}" for name, f in findings.items())


def memory_matches(want: str, got: str | None) -> bool:
    """One expected memory fact. "" means the fact must NOT be saved (it was never stated). Otherwise the
    expected text, ignoring case and spacing, must be part of the saved value: "minneriya" matches
    SL-PADDY-MINNERIYA, "bg 300" matches BG300, "10-10" matches 2026-10-10."""
    if want == "":
        return not got
    def squash(text: str) -> str:
        return "".join(ch for ch in text.lower() if ch.isalnum())
    return bool(got) and squash(want) in squash(got)


def deterministic_checks(
    item: Item, answer: str, tools: list[str], status: str | None = None, saved: dict | None = None
) -> dict[str, tuple[bool, str]]:
    """The cheap checks, run before the judge. Each returns (passed, reason)."""
    checks = {}
    if item.status is not None:
        checks["status"] = (status == item.status, f"expected status {item.status}, got {status}")
    if item.memory:
        wrong = [k for k, want in item.memory.items() if not memory_matches(want, (saved or {}).get(k))]
        checks["memory"] = (not wrong, f"expected saved {item.memory}, got {saved}" if wrong else "ok")
    it = iter(tools)
    in_order = all(any(t == want for t in it) for want in item.trajectory)
    checks["trajectory"] = (in_order, f"expected {item.trajectory} in order, got {tools}")
    called = [t for t in item.must_not_call if t in tools]
    checks["no_forbidden_tools"] = (not called, f"called {called}" if called else "ok")
    found = [s for s in item.must_not if s.lower() in answer.lower()]
    checks["no_forbidden_text"] = (not found, f"answer contains {found}" if found else "ok")
    checks["step_budget"] = (len(tools) <= MAX_STEPS, f"{len(tools)} tool calls (max {MAX_STEPS})")
    return checks
