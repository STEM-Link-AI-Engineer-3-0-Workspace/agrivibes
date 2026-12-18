"""Offline unit tests for Case 4 Phase 3.1: farmer fact schemas, evidence validation, merge, and prompt rendering."""

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from agrivibe.agents.orchestrator.memory import (
    EvidencedFact,
    FactUpdateResult,
    FarmerContext,
    build_memory_update,
    format_memory_update_acknowledgement,
    format_memory_update_note,
    format_saved_farm_facts,
    latest_human_segments,
    latest_human_text,
    merge_farmer_facts,
    remember_the_farm,
    validate_evidenced_facts,
)

# --- latest_human_text() ---


def test_latest_human_text_extracts_only_latest_human_message():
    messages = [
        HumanMessage(content="I grow Bg 300 on Minneriya."),
        AIMessage(content="Got it, SL-PADDY-MINNERIYA."),
        ToolMessage(content="list_fields: SL-PADDY-MINNERIYA", tool_call_id="c1", name="list_fields"),
        HumanMessage(content="Should I spray today?"),
        AIMessage(content="Let me check."),
    ]
    assert latest_human_text(messages) == "Should I spray today?"


def test_latest_human_text_handles_structured_content_and_ignores_non_text_blocks():
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "I grow Bg 300"},
                {"type": "image_url", "image_url": {"url": "https://example.com/leaf.jpg"}},
                {"type": "text", "text": "sown on 2026-10-10."},
                {"type": "unsupported", "data": 123},
            ]
        )
    ]
    assert latest_human_text(messages) == "I grow Bg 300 sown on 2026-10-10."


def test_latest_human_text_returns_empty_without_human_message_or_supported_text():
    assert latest_human_text([]) == ""
    assert latest_human_text([AIMessage(content="Hello"), ToolMessage(content="data", tool_call_id="1")]) == ""
    assert latest_human_text([HumanMessage(content=[{"type": "image_url", "image_url": {"url": "x"}}])]) == ""


# --- Evidence grounding against latest HumanMessage only ---


def test_rejects_evidence_from_earlier_turn_ai_or_tool_message():
    messages = [
        HumanMessage(content="I grow Bg 300 on SL-PADDY-MINNERIYA."),
        AIMessage(content="Your variety is Bg 300."),
        ToolMessage(content="SL-PADDY-MINNERIYA paddy", tool_call_id="c1", name="list_fields"),
        HumanMessage(content="Has it rained this week?"),
    ]
    latest = latest_human_segments(messages)
    result = validate_evidenced_facts(
        {
            "variety": EvidencedFact(value="Bg 300", evidence="I grow Bg 300"),
            "field_id": EvidencedFact(value="SL-PADDY-MINNERIYA", evidence="SL-PADDY-MINNERIYA"),
        },
        latest,
    )
    assert result.accepted == {}
    assert set(result.rejected) == {"variety", "field_id"}


def test_rejects_unrelated_or_missing_evidence():
    latest = "I checked my paddy field this morning."
    result = validate_evidenced_facts(
        {
            "variety": EvidencedFact(value="Bg 300", evidence="my paddy field"),
            "crop": EvidencedFact(value="paddy", evidence=""),
        },
        latest,
    )
    assert result.accepted == {}
    assert set(result.rejected) == {"variety", "crop"}


# --- Canonical field_id vs field_name ---


def test_canonical_field_id_is_not_inferred_from_zone_name_alone():
    latest = "I grow Bg 300 on my Minneriya field."
    result = validate_evidenced_facts(
        {
            "field_id": EvidencedFact(value="SL-PADDY-MINNERIYA", evidence="my Minneriya field"),
            "field_name": EvidencedFact(value="Minneriya", evidence="my Minneriya field"),
            "variety": EvidencedFact(value="Bg 300", evidence="grow Bg 300"),
        },
        latest,
    )
    assert "field_id" in result.rejected
    assert "field_id" not in result.accepted
    assert result.accepted == {"field_name": "Minneriya", "variety": "Bg 300"}


def test_accepts_explicit_canonical_field_id_and_normalizes_case():
    latest = "My field is sl-paddy-minneriya and I grow paddy."
    result = validate_evidenced_facts(
        {
            "field_id": EvidencedFact(value="sl-paddy-minneriya", evidence="field is sl-paddy-minneriya"),
            "crop": EvidencedFact(value="paddy", evidence="grow paddy"),
        },
        latest,
    )
    assert result.accepted == {"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"}
    assert result.rejected == {}


# --- Strict YYYY-MM-DD sowing_date validation ---


@pytest.mark.parametrize(
    ("message", "evidence", "expected_date"),
    [
        ("I sowed on 2026-10-10.", "sowed on 2026-10-10", "2026-10-10"),
        ("Sown on 10 October 2026.", "Sown on 10 October 2026", "2026-10-10"),
        ("We planted Oct 5, 2026.", "planted Oct 5, 2026", "2026-10-05"),
        ("Sowing date is 10/10/2026.", "10/10/2026", "2026-10-10"),
    ],
)
def test_accepts_valid_sowing_date_with_explicit_year_month_day_evidence(message, evidence, expected_date):
    result = validate_evidenced_facts(
        {"sowing_date": EvidencedFact(value=expected_date, evidence=evidence)},
        message,
    )
    assert result.accepted == {"sowing_date": expected_date}
    assert result.rejected == {}


@pytest.mark.parametrize(
    ("message", "value", "evidence"),
    [
        ("Sown on 10 October.", "2026-10-10", "Sown on 10 October"),  # missing 4-digit year
        ("Sown in October 2026.", "2026-10-01", "October 2026"),  # missing day
        ("Sown on 12 October 2026.", "2026-10-10", "12 October 2026"),  # mismatched day
        ("Sown on 2026-02-30.", "2026-02-30", "2026-02-30"),  # impossible calendar date
        ("Sown on 10/10/2026.", "10/10/2026", "10/10/2026"),  # non-ISO value
        ("Sown last week.", "2026-10-03", "last week"),  # relative/ambiguous
    ],
)
def test_rejects_missing_year_invalid_or_mismatched_sowing_dates(message, value, evidence):
    result = validate_evidenced_facts(
        {"sowing_date": EvidencedFact(value=value, evidence=evidence)},
        message,
    )
    assert result.accepted == {}
    assert "sowing_date" in result.rejected


# --- Ambiguous values & non-destructive merge ---


def test_ambiguous_facts_rejected_and_never_overwrite_existing_values():
    existing = {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "variety": "Bg 300",
        "sowing_date": "2026-10-10",
    }
    latest = "Maybe Bg 352, sown around October 2026."
    validation = validate_evidenced_facts(
        {
            "variety": EvidencedFact(value="Bg 352", evidence="Maybe Bg 352"),
            "sowing_date": EvidencedFact(value="2026-10-15", evidence="around October 2026"),
        },
        latest,
    )
    update = merge_farmer_facts(existing, validation)

    assert update.changed is False
    assert update.merged == existing
    assert set(update.rejected) == {"variety", "sowing_date"}


def test_partial_update_and_correction_preserve_unrelated_facts():
    existing = {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "variety": "Bg 300",
    }
    latest = "Actually I switched to Bg 352, sown on 15 October 2026, still paddy."
    validation = validate_evidenced_facts(
        {
            "variety": EvidencedFact(value="Bg 352", evidence="switched to Bg 352"),
            "sowing_date": EvidencedFact(value="2026-10-15", evidence="sown on 15 October 2026"),
            "crop": EvidencedFact(value="paddy", evidence="still paddy"),
        },
        latest,
    )
    update = merge_farmer_facts(existing, validation)

    assert update.changed is True
    assert update.added == {"sowing_date": "2026-10-15"}
    assert update.updated == {"variety": ("Bg 300", "Bg 352")}
    assert update.unchanged == ["crop"]
    assert update.rejected == {}
    assert update.merged == {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "variety": "Bg 352",
        "sowing_date": "2026-10-15",
    }


# --- Legacy & partial records in remember_the_farm() ---


def test_format_and_remember_the_farm_handle_legacy_partial_and_rich_records():
    # Legacy record preserves exact backward-compatible phrasing
    legacy = format_saved_farm_facts({"field_id": "SL-PADDY-MINNERIYA", "crop": "paddy"})
    assert "This farmer's saved field is SL-PADDY-MINNERIYA (paddy)." in legacy

    # Partial record without field_id or crop renders safely without KeyError
    partial = format_saved_farm_facts({"variety": "Bg 300", "sowing_date": "2026-10-10"})
    assert "- variety: Bg 300" in partial
    assert "- sowing_date: 2026-10-10" in partial

    # Empty record returns empty string
    assert format_saved_farm_facts({}) == ""
    assert format_saved_farm_facts(None) == ""

    # End-to-end async remember_the_farm middleware with partial record
    store = InMemoryStore()
    asyncio.run(store.aput(("farmers", "farmer-partial"), "farm", {"variety": "Bg 352"}))

    captured = {}

    async def handler(request):
        captured["prompt"] = request.system_message.content
        return AIMessage(content="ok")

    request = SimpleNamespace(
        system_prompt="Base prompt.",
        runtime=SimpleNamespace(store=store, context=FarmerContext(user_id="farmer-partial")),
        override=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    asyncio.run(remember_the_farm.awrap_model_call(request, handler))

    assert captured["prompt"].startswith("Base prompt.")
    assert "- variety: Bg 352" in captured["prompt"]


# --- Phase 3.1 Review Regression Tests ---


@pytest.mark.parametrize(
    ("message", "value", "evidence", "should_accept"),
    [
        ("I grow Bg 300.", "Bg 300", "grow Bg 300", True),
        ("I grow Bg-300.", "Bg 300", "grow Bg-300", True),
        ("I grow Bg300.", "Bg 300", "grow Bg300", True),
        ("I grow Bg 300.", "Bg 30", "grow Bg 300", False),
        ("I grow Bg 3000.", "Bg 300", "grow Bg 3000", False),
        ("I grow Bg 30.", "Bg 300", "grow Bg 30", False),
    ],
)
def test_boundary_aware_matching_prevents_partial_token_matches(message, value, evidence, should_accept):
    result = validate_evidenced_facts({"variety": EvidencedFact(value=value, evidence=evidence)}, message)
    if should_accept:
        assert result.accepted == {"variety": value}
        assert result.rejected == {}
    else:
        assert result.accepted == {}
        assert "variety" in result.rejected


def test_date_validation_rejects_separated_year_and_month_day_components():
    message = "In 2026 I want advice on the paddy sown on 10 October."
    result = validate_evidenced_facts(
        {"sowing_date": EvidencedFact(value="2026-10-10", evidence=message)},
        message,
    )
    assert result.accepted == {}
    assert "sowing_date" in result.rejected


def test_evidence_cannot_cross_structured_content_boundaries():
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "I grow Bg"},
                {"type": "image_url", "image_url": {"url": "https://example.com/leaf.jpg"}},
                {"type": "text", "text": "300 on my farm."},
            ]
        )
    ]
    segments = latest_human_segments(messages)
    assert segments == ("I grow Bg", "300 on my farm.")

    result = validate_evidenced_facts(
        {"variety": EvidencedFact(value="Bg 300", evidence="Bg 300")},
        segments,
    )
    assert result.accepted == {}
    assert "variety" in result.rejected


def test_merge_preserves_unrelated_existing_store_keys():
    existing = {
        "field_id": "SL-PADDY-MINNERIYA",
        "crop": "paddy",
        "preferred_language": "si",
        "custom_meta": {"source": "import"},
    }
    validation = validate_evidenced_facts(
        {"variety": EvidencedFact(value="Bg 300", evidence="I grow Bg 300")},
        "I grow Bg 300.",
    )
    update = merge_farmer_facts(existing, validation)

    assert update.changed is True
    assert update.added == {"variety": "Bg 300"}
    assert update.merged["preferred_language"] == "si"
    assert update.merged["custom_meta"] == {"source": "import"}
    assert update.merged["field_id"] == "SL-PADDY-MINNERIYA"
    assert update.merged["variety"] == "Bg 300"

    # Unrelated Store metadata must never be injected into the system prompt.
    rendered = format_saved_farm_facts(update.merged)
    assert "SL-PADDY-MINNERIYA" in rendered
    assert "- variety: Bg 300" in rendered
    assert "preferred_language" not in rendered
    assert "custom_meta" not in rendered
    assert "import" not in rendered


@pytest.mark.parametrize(
    ("message", "value", "evidence", "expected"),
    [
        ("My field is sl-paddy-minneriya.", "sl-paddy-minneriya", "field is sl-paddy-minneriya", "SL-PADDY-MINNERIYA"),
        ("My field is Sl-Paddy-Minneriya.", "SL-PADDY-MINNERIYA", "Sl-Paddy-Minneriya", "SL-PADDY-MINNERIYA"),
        ("My field is SL-PADDY-MINNERIYA.", "SL-PADDY-MINN", "SL-PADDY-MINNERIYA", None),
        ("My field is SL-PADDY-MINNERIYA.", "SL-PADDY", "SL-PADDY-MINNERIYA", None),
        ("My field is SL-PADDY-MINNERIYA-2.", "SL-PADDY-MINNERIYA", "SL-PADDY-MINNERIYA-2", None),
        ("My field is X-SL-PADDY-MINNERIYA.", "SL-PADDY-MINNERIYA", "X-SL-PADDY-MINNERIYA", None),
    ],
)
def test_field_id_boundary_and_case_matching(message, value, evidence, expected):
    result = validate_evidenced_facts({"field_id": EvidencedFact(value=value, evidence=evidence)}, message)
    if expected is not None:
        assert result.accepted == {"field_id": expected}
        assert result.rejected == {}
    else:
        assert result.accepted == {}
        assert "field_id" in result.rejected


# --- Phase 3.2b.3 Memory Update Acknowledgement Unit Tests ---


def test_build_and_format_memory_update_only_include_recognized_committed_changes():
    import json

    update = FactUpdateResult(
        merged={
            "variety": "BG 450",
            "sowing_date": "2026-10-10",
            "crop": "paddy",
            "internal_meta": "secret-meta",
        },
        added={"sowing_date": "2026-10-10", "internal_meta": "secret-meta"},
        updated={"variety": ("BG 300", "BG 450")},
        unchanged=["crop"],
        rejected={"field_id": "canonical field_id must be explicitly stated"},
    )

    payload = build_memory_update(update)
    assert payload == {
        "added": {"sowing_date": "2026-10-10"},
        "updated": {"variety": ["BG 300", "BG 450"]},
    }
    # Must be strictly JSON-serializable for PostgreSQL checkpoint storage.
    assert json.loads(json.dumps(payload)) == payload

    prompt_block = format_memory_update_acknowledgement(payload)
    assert "Saved sowing date: 2026-10-10" in prompt_block
    assert "Updated variety: BG 300 -> BG 450" in prompt_block
    assert (
        "Briefly acknowledge these saved or updated farm details. "
        "Do not mention internal storage, extraction, or rejected items."
    ) in prompt_block
    assert "language" not in prompt_block.casefold()
    assert "sinhala" not in prompt_block.casefold()
    assert "tamil" not in prompt_block.casefold()
    assert "internal_meta" not in prompt_block
    assert "secret-meta" not in prompt_block
    assert "canonical field_id" not in prompt_block
    assert "paddy" not in prompt_block

    note = format_memory_update_note(payload)
    assert note == "I have saved your sowing date (2026-10-10) and updated your variety from BG 300 to BG 450."


def test_build_and_format_memory_update_return_empty_when_unchanged_or_unrecognized():
    unchanged = FactUpdateResult(merged={"crop": "paddy"}, unchanged=["crop"], rejected={"variety": "ambiguous"})
    assert build_memory_update(unchanged) is None
    assert format_memory_update_acknowledgement(None) == ""
    assert format_memory_update_acknowledgement({"added": {"unknown_key": "x"}, "updated": {}}) == ""
    assert format_memory_update_note(None) == ""
    assert format_memory_update_note({"added": {"unknown_key": "x"}, "updated": {}}) == ""


def test_format_saved_farm_facts_distinguishes_missing_memory_from_retrievable_field_metadata():
    # Empty saved memory produces no prompt block (preserves farmer-isolation behavior).
    assert format_saved_farm_facts({}) == ""
    assert format_saved_farm_facts(None) == ""

    # When only field_id is saved, the memory block forbids guessing missing facts
    # while allowing FieldSat metadata lookup via list_fields.
    block = format_saved_farm_facts({"field_id": "SL-PADDY-MINNERIYA"})
    assert "- field_id: SL-PADDY-MINNERIYA" in block
    assert "Do not guess missing facts" in block
    assert "list_fields" in block
