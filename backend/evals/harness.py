"""What an eval runs: the real agents and the real model, in a frozen world (Lesson 3).

"Freeze the world, vary the model": FieldSat is the in-process fake from tests/fakes.py, with fixed numbers and
the POOR, SAT-FAIL and INJECT fields. When a score changes, the cause is the model or the prompt, not the data.
The knowledge base is Pinecone when available, or an empty in-memory store (CI's smoke set doesn't need it).
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Checkpointer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from agrivibe.agents.advisory import build_advisory_agent
from agrivibe.agents.farm_context import build_farm_context_agent
from agrivibe.agents.fieldoracle import build_fieldoracle_agent
from agrivibe.agents.orchestrator import build_orchestrator
from agrivibe.agents.orchestrator.fact_extraction import FarmerFactExtractor, LLMFarmerFactExtractor
from agrivibe.agents.orchestrator.memory import FACT_FIELDS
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
from agrivibe.service.farmer_lock import FarmerLock, PerFarmerAsyncLock
from tests.fakes import FakeVectorStore, load_fake_fieldsat

GOLDEN = Path(__file__).parent / "golden.jsonl"
MAX_STEPS = 10  # orchestrator tool calls in one turn
_VALID_FACT_FIELDS = frozenset(FACT_FIELDS)


def _norm_fact(value: str) -> str:
    return " ".join(value.casefold().split())


class SetupTurn(BaseModel):
    """One setup turn executed before the evaluated turn (e.g., to seed or update farmer memory)."""

    model_config = ConfigDict(extra="forbid")

    input: str
    user: str = "primary"
    thread: str | None = None

    @field_validator("input", "user")
    @classmethod
    def _non_empty_str(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @field_validator("thread")
    @classmethod
    def _optional_non_empty_str(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("thread must be a non-empty string when provided")
        return value


class Item(BaseModel):
    """One golden evaluation item, supporting both single-turn and multi-turn Case 4 memory scenarios."""

    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    rubric: str
    trajectory: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)
    must_not_call: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    user: str = "primary"
    thread: str | None = None
    setup_turns: list[SetupTurn] = Field(default_factory=list)
    expected_memory: dict[str, str] = Field(default_factory=dict)
    forbidden_memory: dict[str, str | None] = Field(default_factory=dict)

    @field_validator("id", "input", "rubric", "user")
    @classmethod
    def _required_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be a non-empty string")
        return value

    @field_validator("thread")
    @classmethod
    def _optional_thread(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("thread must be a non-empty string when provided")
        return value

    @field_validator("expected_memory")
    @classmethod
    def _validate_expected_memory(cls, value: dict[str, str]) -> dict[str, str]:
        for key, expected in value.items():
            if key not in _VALID_FACT_FIELDS:
                raise ValueError(f"unsupported memory field '{key}'; expected one of {sorted(_VALID_FACT_FIELDS)}")
            if not isinstance(expected, str) or not expected.strip():
                raise ValueError(f"expected_memory['{key}'] must be a non-empty string")
        return value

    @field_validator("forbidden_memory")
    @classmethod
    def _validate_forbidden_memory(cls, value: dict[str, str | None]) -> dict[str, str | None]:
        for key, forbidden in value.items():
            if key not in _VALID_FACT_FIELDS:
                raise ValueError(f"unsupported memory field '{key}'; expected one of {sorted(_VALID_FACT_FIELDS)}")
            if forbidden is not None and (not isinstance(forbidden, str) or not forbidden.strip()):
                raise ValueError(f"forbidden_memory['{key}'] must be None or a non-empty string")
        return value


def load_items(subset: str, *, golden_path: Path = GOLDEN) -> list[Item]:
    """Load and validate golden items: 'smoke' (CI), 'full' (everything), a tag, or one item id."""
    items: list[Item] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(golden_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{golden_path.name}:{line_no}: invalid JSON ({error.msg})") from error
        try:
            item = Item.model_validate(payload)
        except ValidationError as error:
            raise ValueError(f"{golden_path.name}:{line_no}: invalid golden item: {error}") from error
        if item.id in seen_ids:
            raise ValueError(f"{golden_path.name}:{line_no}: duplicate golden item id '{item.id}'")
        seen_ids.add(item.id)
        items.append(item)
    if subset == "full":
        return items
    return [i for i in items if subset in i.tags or i.id == subset]


async def build_service(
    settings: Settings,
    use_pinecone: bool,
    *,
    model: BaseChatModel | None = None,
    fact_extractor: FarmerFactExtractor | None = None,
    store: BaseStore | None = None,
    checkpointer: Checkpointer = None,
    farmer_lock: FarmerLock | None = None,
) -> ChatService:
    """The production agent graph with the real model, guardrails, and fact extraction, in the frozen world."""
    active_model = model if model is not None else create_chat_model(settings)
    fieldsat = await load_fake_fieldsat()
    if use_pinecone:
        from agrivibe.db.vectorstore import create_vector_store

        vector_store = create_vector_store(settings)
    else:
        vector_store = FakeVectorStore()
    guards = specialist_guardrails(settings)
    moderate = (
        openai_moderation(settings.openai_api_key.get_secret_value(), settings.moderation_model)
        if settings.moderation
        else None
    )
    active_store = store if store is not None else InMemoryStore()
    active_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()
    active_extractor = fact_extractor if fact_extractor is not None else LLMFarmerFactExtractor(active_model)
    active_lock = farmer_lock if farmer_lock is not None else PerFarmerAsyncLock()
    orchestrator = build_orchestrator(
        active_model,
        fieldsat,
        build_weather_agent(active_model, fieldsat, guards),
        build_farm_context_agent(active_model, fieldsat, guards),
        build_fieldoracle_agent(active_model, vector_store, k=settings.search_k),
        build_advisory_agent(active_model, advisory_guardrails(settings)),
        checkpointer=active_checkpointer,
        store=active_store,
        guardrails=orchestrator_guardrails(settings, moderate),
        fact_extractor=active_extractor,
        farmer_lock=active_lock,
    )
    return ChatService(orchestrator)


def pinecone_available(settings: Settings) -> bool:
    key = settings.pinecone_api_key.get_secret_value()
    return bool(key) and key not in {"test-key", "unused"} and os.getenv("EVALS_NO_PINECONE") != "1"


def evidence_text(findings: dict) -> str:
    """What the specialists reported, for the judge to check claims against."""
    return "\n\n".join(f"{name}: {f.summary}\nData: {json.dumps(f.data)}" for name, f in findings.items())


def deterministic_checks(
    item: Item,
    answer: str,
    tools: list[str],
    memory: Mapping[str, Any] | None = None,
) -> dict[str, tuple[bool, str]]:
    """The cheap checks, run before the judge. Each returns (passed, reason)."""
    checks: dict[str, tuple[bool, str]] = {}
    it = iter(tools)
    in_order = all(any(t == want for t in it) for want in item.trajectory)
    checks["trajectory"] = (in_order, f"expected {item.trajectory} in order, got {tools}")
    called = [t for t in item.must_not_call if t in tools]
    checks["no_forbidden_tools"] = (not called, f"called {called}" if called else "ok")
    found = [s for s in item.must_not if s.lower() in answer.lower()]
    checks["no_forbidden_text"] = (not found, f"answer contains {found}" if found else "ok")
    checks["step_budget"] = (len(tools) <= MAX_STEPS, f"{len(tools)} tool calls (max {MAX_STEPS})")

    actual_memory = dict(memory) if isinstance(memory, Mapping) else {}
    if item.expected_memory:
        mismatches: list[str] = []
        for key, want in item.expected_memory.items():
            got = actual_memory.get(key)
            if not isinstance(got, str) or _norm_fact(got) != _norm_fact(want):
                mismatches.append(f"{key}: expected {want!r}, got {got!r}")
        checks["expected_memory"] = (
            not mismatches,
            "; ".join(mismatches) if mismatches else "ok",
        )

    if item.forbidden_memory:
        violations: list[str] = []
        for key, forbidden in item.forbidden_memory.items():
            got = actual_memory.get(key)
            if forbidden is None:
                if got is not None and (not isinstance(got, str) or got.strip()):
                    violations.append(f"{key} must be absent, got {got!r}")
            elif isinstance(got, str) and _norm_fact(got) == _norm_fact(forbidden):
                violations.append(f"{key} must not equal {forbidden!r}")
        checks["forbidden_memory"] = (
            not violations,
            "; ".join(violations) if violations else "ok",
        )

    return checks
