"""Central memory: what the orchestrator and the specialists share, and for how long.

- Context (`FarmerContext`): who is asking. The app passes it with every run. Agents read it
  and never change it.
- State (`AgriVibeState`): one conversation, saved per thread_id by the checkpointer.
  `messages` belong to the orchestrator alone. `requirements` and `findings` are the shared
  workflow state: specialist tools read the requirements and write their findings.
- Store: what outlives a conversation. Each farmer's saved farm facts, under ("farmers", user_id).
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Annotated, Any, NotRequired, TypedDict

from langchain.agents import AgentState
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ConfigDict, Field

FACT_FIELDS = ("field_id", "field_name", "crop", "variety", "sowing_date")
_FACT_LABELS: dict[str, str] = {
    "field_id": "field ID",
    "field_name": "field name",
    "crop": "crop",
    "variety": "variety",
    "sowing_date": "sowing date",
}

_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$", re.ASCII)
_AMBIGUOUS_PHRASES = (
    "unknown",
    "n/a",
    "none",
    "null",
    "maybe",
    "not sure",
    "unsure",
    "approx",
    "approximately",
    "around",
    "probably",
    "roughly",
    "last week",
    "last month",
    "recently",
    "yesterday",
    "today",
    "soon",
)
_AMBIGUOUS_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase) for phrase in _AMBIGUOUS_PHRASES) + r")\b",
    re.IGNORECASE,
)
_MONTH_NAMES: dict[int, tuple[str, ...]] = {
    1: ("january", "jan"),
    2: ("february", "feb"),
    3: ("march", "mar"),
    4: ("april", "apr"),
    5: ("may",),
    6: ("june", "jun"),
    7: ("july", "jul"),
    8: ("august", "aug"),
    9: ("september", "sept", "sep"),
    10: ("october", "oct"),
    11: ("november", "nov"),
    12: ("december", "dec"),
}


class EvidencedFact(BaseModel):
    """A normalized farmer fact paired with verbatim evidence from the latest farmer message."""

    model_config = ConfigDict(extra="forbid")

    value: str = Field(description="Normalized fact value (e.g. 'SL-PADDY-MINNERIYA', 'Bg 300', '2026-10-10').")
    evidence: str = Field(
        description="Exact short phrase copied verbatim from the farmer's latest message supporting this value."
    )


class FarmerMemoryRecord(BaseModel):
    """Long-term farmer facts stored under ('farmers', user_id), key 'farm'."""

    model_config = ConfigDict(extra="ignore")

    field_id: str | None = None
    field_name: str | None = None
    crop: str | None = None
    variety: str | None = None
    sowing_date: str | None = None

    def to_store_dict(self) -> dict[str, str]:
        return {k: v for k, v in self.model_dump(exclude_none=True).items() if isinstance(v, str) and v.strip()}


@dataclass(frozen=True)
class FactValidationResult:
    """Outcome of validating evidenced farmer-fact candidates against the latest farmer message."""

    accepted: dict[str, str] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FactUpdateResult:
    """Result of merging validated farmer facts into an existing farm memory record."""

    merged: dict[str, Any] = field(default_factory=dict)
    added: dict[str, str] = field(default_factory=dict)
    updated: dict[str, tuple[str, str]] = field(default_factory=dict)
    unchanged: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated)


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _value_matches_evidence(value: str, evidence: str) -> bool:
    """Boundary-aware match allowing space/hyphen variants (Bg 300 / Bg-300 / Bg300) without partial-token matches."""
    parts = re.findall(r"[a-z]+|\d+", value.casefold())
    if not parts:
        return False
    pattern = r"(?<![a-z0-9])" + r"[\s-]*".join(re.escape(part) for part in parts) + r"(?![a-z0-9])"
    return bool(re.search(pattern, _normalize_text(evidence)))


def _is_ambiguous(text: str) -> bool:
    return bool(_AMBIGUOUS_PATTERN.search(text))


def latest_human_segments(messages: Sequence[BaseMessage]) -> tuple[str, ...]:
    """Return text segments from ONLY the latest HumanMessage without crossing non-text content boundaries.

    Ignores earlier human turns, AIMessages, ToolMessages, and unsupported non-text blocks.
    """
    human_messages = [m for m in messages if isinstance(m, HumanMessage)]
    if not human_messages:
        return ()

    content = human_messages[-1].content
    if isinstance(content, str):
        cleaned = content.strip()
        return (cleaned,) if cleaned else ()
    if isinstance(content, list):
        segments: list[str] = []
        for block in content:
            if isinstance(block, str):
                cleaned = block.strip()
                if cleaned:
                    segments.append(cleaned)
            elif isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                cleaned = block["text"].strip()
                if cleaned:
                    segments.append(cleaned)
        return tuple(segments)
    return ()


def latest_human_text(messages: Sequence[BaseMessage]) -> str:
    """Return joined text from ONLY the latest HumanMessage (for display/simple callers)."""
    return " ".join(latest_human_segments(messages))


def _evidence_matches_date(parsed: date, evidence: str) -> bool:
    """Verify the evidence contains one complete date expression with exact year, month, and day together."""
    norm = _normalize_text(evidence)
    year_str = f"{parsed.year:04d}"
    month = parsed.month
    day = parsed.day

    # 1. Exact ISO YYYY-MM-DD
    if re.search(rf"(?<!\d){year_str}-{month:02d}-{day:02d}(?!\d)", norm):
        return True

    month_names = "|".join(_MONTH_NAMES[month])
    day_pattern = rf"(?:0?{day})(?:st|nd|rd|th)?"

    # 2. Complete English month-name date expressions containing day, month, and 4-digit year together
    if re.search(rf"(?<!\d){day_pattern}\s+(?:of\s+)?(?:{month_names}),?\s+{year_str}(?!\d)", norm):
        return True
    if re.search(rf"\b(?:{month_names})\s+{day_pattern},?\s+{year_str}(?!\d)", norm):
        return True

    # 3. Complete numeric DMY (Sri Lankan) or YMD with explicit separators
    if re.search(rf"(?<!\d)0?{day}[/-]0?{month}[/-]{year_str}(?!\d)", norm):
        return True
    return bool(re.search(rf"(?<!\d){year_str}[/-]0?{month}[/-]0?{day}(?!\d)", norm))


def validate_evidenced_facts(
    candidates: Mapping[str, EvidencedFact | None],
    latest_farmer_source: str | Sequence[str],
) -> FactValidationResult:
    """Validate each evidenced fact against the farmer's latest message segment(s).

    - Evidence must appear verbatim (case/whitespace-normalized) inside a single text segment
      of the farmer's latest message (never crossing image/non-text block boundaries).
    - Canonical `field_id` must appear explicitly in the evidence (never inferred from a zone name).
    - `sowing_date` must be a valid strict YYYY-MM-DD date with one complete matching date expression.
    - Ambiguous/placeholder values or evidence are rejected.
    """
    accepted: dict[str, str] = {}
    rejected: dict[str, str] = {}

    if isinstance(latest_farmer_source, str):
        norm_segments = tuple(s for s in (_normalize_text(latest_farmer_source),) if s)
    else:
        norm_segments = tuple(s for seg in latest_farmer_source if isinstance(seg, str) and (s := _normalize_text(seg)))

    for key, fact in candidates.items():
        if fact is None:
            continue
        if key not in FACT_FIELDS:
            rejected[key] = f"unsupported fact field '{key}'"
            continue
        if not norm_segments:
            rejected[key] = "no latest farmer message available to verify evidence"
            continue

        value = fact.value.strip()
        evidence = fact.evidence.strip()
        if not value:
            rejected[key] = "fact value is empty"
            continue
        if len(evidence) < 2:
            rejected[key] = "evidence phrase is missing or too short"
            continue
        if _is_ambiguous(value) or _is_ambiguous(evidence):
            rejected[key] = "fact or evidence is ambiguous; ask farmer to clarify"
            continue

        norm_evidence = _normalize_text(evidence)
        if not any(norm_evidence in seg for seg in norm_segments):
            rejected[key] = "evidence was not found in the farmer's latest message"
            continue

        if key == "field_id":
            # Canonical field_id must be explicitly stated by the farmer, never inferred from a zone name.
            if not re.search(rf"(?<![a-z0-9-]){re.escape(value.casefold())}(?![a-z0-9-])", norm_evidence):
                rejected[key] = "canonical field_id must be explicitly stated in the farmer's message"
                continue
            accepted[key] = value.upper()
        elif key == "sowing_date":
            if not _ISO_DATE_PATTERN.fullmatch(value):
                rejected[key] = "sowing_date must be strict YYYY-MM-DD; ask farmer to confirm the full date"
                continue
            try:
                parsed_date = date.fromisoformat(value)
            except ValueError:
                rejected[key] = "sowing_date is not a valid calendar date"
                continue
            if not _evidence_matches_date(parsed_date, evidence):
                rejected[key] = (
                    "evidence must contain one complete date expression with matching 4-digit year, month, and day"
                )
                continue
            accepted[key] = parsed_date.isoformat()
        else:
            # field_name, crop, variety: boundary-aware match in evidence.
            if not _value_matches_evidence(value, evidence):
                rejected[key] = f"value '{value}' is not supported by the provided evidence"
                continue
            accepted[key] = value

    return FactValidationResult(accepted=accepted, rejected=rejected)


def merge_farmer_facts(
    existing: Mapping[str, Any] | None,
    validation: FactValidationResult,
) -> FactUpdateResult:
    """Merge validated facts into an existing farm record while preserving unrelated Store keys."""
    merged: dict[str, Any] = dict(existing) if existing else {}
    added: dict[str, str] = {}
    updated: dict[str, tuple[str, str]] = {}
    unchanged: list[str] = []

    for key, new_value in validation.accepted.items():
        old_value = merged.get(key)
        if old_value is None:
            merged[key] = new_value
            added[key] = new_value
        elif old_value != new_value:
            merged[key] = new_value
            updated[key] = (str(old_value), new_value)
        else:
            unchanged.append(key)

    # Changing field_name to a different field invalidates any previous field_id unless
    # a verified new field_id was explicitly provided in the same update.
    if "field_id" not in validation.accepted and isinstance(merged.get("field_id"), str):
        existing_id_tokens = set(re.findall(r"[a-z0-9]+", merged["field_id"].casefold()))
        if (
            "field_name" in updated
            and _normalize_text(updated["field_name"][0]) != _normalize_text(updated["field_name"][1])
        ):
            merged.pop("field_id", None)
        elif "field_name" in added:
            new_name_tokens = {
                tok
                for tok in re.findall(r"[a-z0-9]+", added["field_name"].casefold())
                if tok not in {"field", "farm", "paddy", "estate", "plot", "land", "the", "my", "in", "of"}
            }
            if new_name_tokens and not (new_name_tokens & existing_id_tokens):
                merged.pop("field_id", None)

    return FactUpdateResult(
        merged=merged,
        added=added,
        updated=updated,
        unchanged=unchanged,
        rejected=dict(validation.rejected),
    )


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


class MemoryUpdate(TypedDict):
    """Turn-scoped record of committed farmer-memory changes (JSON-serializable)."""

    added: dict[str, str]
    updated: dict[str, list[str]]  # field -> [old_value, new_value]


def build_memory_update(result: FactUpdateResult) -> MemoryUpdate | None:
    """Build a JSON-serializable summary of committed recognized additions/updates, or None."""
    if not result.changed:
        return None
    added = {
        key: value.strip()
        for key in FACT_FIELDS
        if isinstance((value := result.added.get(key)), str) and value.strip()
    }
    updated: dict[str, list[str]] = {}
    for key in FACT_FIELDS:
        if key not in result.updated:
            continue
        old, new = result.updated[key]
        if isinstance(old, str) and isinstance(new, str) and old.strip() and new.strip():
            updated[key] = [old.strip(), new.strip()]
    if not added and not updated:
        return None
    return MemoryUpdate(added=added, updated=updated)


class AgriVibeState(AgentState):
    """The orchestrator's state: its messages, plus the shared workflow state."""

    requirements: NotRequired[Requirements]
    findings: Annotated[dict[str, Finding], merge_findings]
    memory_update: NotRequired[MemoryUpdate | None]


def format_saved_farm_facts(raw: Mapping[str, Any] | None) -> str:
    """Safely format only recognized farm facts for system-prompt injection.

    Unrelated Store metadata keys are preserved in storage by `merge_farmer_facts`
    and intentionally excluded from prompt rendering here.
    """
    if not raw or not isinstance(raw, Mapping):
        return ""
    recognized = {
        key: value.strip()
        for key in FACT_FIELDS
        if isinstance((value := raw.get(key)), str) and value.strip()
    }
    facts = FarmerMemoryRecord.model_validate(recognized).to_store_dict()
    if not facts:
        return ""

    sections: list[str] = []
    if "field_id" in facts and "crop" in facts:
        sections.append(
            f"This farmer's saved field is {facts['field_id']} ({facts['crop']}). "
            "Use it when they do not name a field."
        )

    has_extra_facts = any(k not in {"field_id", "crop"} for k in facts)
    if has_extra_facts or not sections:
        lines = "\n".join(f"- {key}: {facts[key]}" for key in FACT_FIELDS if key in facts)
        sections.append(
            "Saved farm facts:\n"
            f"{lines}\n"
            "Use these saved facts when relevant. Do not guess missing facts; "
            "if a tool such as list_fields can look up registered field details, use it rather than guessing."
        )

    return "\n\n".join(sections)


def _sanitized_memory_update(memory_update: Mapping[str, Any] | None) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Extract only recognized added/updated farm facts from a turn-scoped memory_update."""
    if not memory_update or not isinstance(memory_update, Mapping):
        return {}, {}

    raw_added = memory_update.get("added")
    added: dict[str, str] = {}
    if isinstance(raw_added, Mapping):
        for key in FACT_FIELDS:
            value = raw_added.get(key)
            if isinstance(value, str) and value.strip():
                added[key] = value.strip()

    raw_updated = memory_update.get("updated")
    updated: dict[str, tuple[str, str]] = {}
    if isinstance(raw_updated, Mapping):
        for key in FACT_FIELDS:
            pair = raw_updated.get(key)
            if (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
                and pair[0].strip()
                and pair[1].strip()
            ):
                updated[key] = (pair[0].strip(), pair[1].strip())

    return added, updated


def format_memory_update_acknowledgement(memory_update: Mapping[str, Any] | None) -> str:
    """Format a concise system-prompt instruction to acknowledge committed farm-memory updates.

    Includes only committed recognized additions and updates. Never includes rejected facts,
    unchanged facts, raw evidence, internal extraction labels, or unrelated Store metadata.
    """
    added, updated = _sanitized_memory_update(memory_update)
    if not added and not updated:
        return ""

    lines: list[str] = []
    for key in FACT_FIELDS:
        if key in added:
            lines.append(f"- Saved {_FACT_LABELS[key]}: {added[key]}")
        elif key in updated:
            old_val, new_val = updated[key]
            lines.append(f"- Updated {_FACT_LABELS[key]}: {old_val} -> {new_val}")

    return (
        "Committed farm-memory updates for this turn:\n"
        + "\n".join(lines)
        + "\nBriefly acknowledge these saved or updated farm details. "
        "Do not mention internal storage, extraction, or rejected items. "
        "For updated items (old -> new), explicitly state both the previous value and the new value."
    )


def format_memory_update_note(memory_update: Mapping[str, Any] | None) -> str:
    """Format a short farmer-facing note for return_direct tool replies when memory was committed."""
    added, updated = _sanitized_memory_update(memory_update)
    if not added and not updated:
        return ""

    clauses: list[str] = []
    if added:
        saved_items = ", ".join(f"{_FACT_LABELS[k]} ({added[k]})" for k in FACT_FIELDS if k in added)
        clauses.append(f"saved your {saved_items}")
    if updated:
        updated_items = ", ".join(
            f"{_FACT_LABELS[k]} from {updated[k][0]} to {updated[k][1]}" for k in FACT_FIELDS if k in updated
        )
        clauses.append(f"updated your {updated_items}")

    return f"I have {' and '.join(clauses)}."


@dynamic_prompt
async def remember_the_farm(request: ModelRequest[FarmerContext]) -> str:
    """Adds the farmer's saved facts, from the store, to the orchestrator's system prompt.

    This runs before every model call, so a new conversation already knows the facts the
    farmer provided last time, and the current turn acknowledges newly committed updates.
    """
    prompt = request.system_prompt or ""
    sections: list[str] = [prompt] if prompt else []

    store = request.runtime.store
    # Without a store (the orchestrator was built without one) there is nothing to remember.
    saved = await store.aget(("farmers", request.runtime.context.user_id), "farm") if store else None
    if saved is not None and saved.value:
        block = format_saved_farm_facts(saved.value)
        if block:
            sections.append(block)

    state = getattr(request, "state", None)
    memory_update = state.get("memory_update") if isinstance(state, Mapping) else None
    ack_block = format_memory_update_acknowledgement(memory_update)
    if ack_block:
        sections.append(ack_block)

    return "\n\n".join(sections)
