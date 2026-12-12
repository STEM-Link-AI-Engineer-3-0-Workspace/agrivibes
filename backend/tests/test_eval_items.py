"""The golden set and the harness checks that Cases 4 and 5 added (multi-turn items, saved facts, status)."""

import pytest

from evals.harness import Item, deterministic_checks, load_items, memory_matches


def test_golden_ids_and_inputs_are_unique():
    items = load_items("full")
    assert len({i.id for i in items}) == len(items)
    # The Langfuse runner finds an item by its input, so two items must never share one.
    assert len({i.input for i in items}) == len(items)


@pytest.mark.parametrize("case", ["case4", "case5"])
def test_each_case_has_at_least_eight_items_with_a_rubric(case):
    items = [i for i in load_items("full") if case in i.tags]
    assert len(items) >= 8
    assert all(i.rubric for i in items)


@pytest.mark.parametrize(("want", "got", "ok"), [
    ("minneriya", "SL-PADDY-MINNERIYA", True),
    ("BG 300", "BG300", True),
    ("10-10", "2026-10-10", True),
    ("kala", "SL-PADDY-MINNERIYA", False),
    ("BG 300", None, False),
    ("", None, True),  # "" means: must not be saved
    ("", "BG 300", False),
])
def test_memory_matches(want, got, ok):
    assert memory_matches(want, got) is ok


def test_status_and_memory_checks_only_run_when_the_item_asks_for_them():
    plain = Item(id="x", input="q", rubric="r")
    assert set(deterministic_checks(plain, "a", [])) == {"trajectory", "no_forbidden_tools", "no_forbidden_text",
                                                          "step_budget"}

    item = Item(id="y", input="q", rubric="r", status="needs_clarification", memory={"variety": "BG 300"})
    checks = deterministic_checks(item, "Which field is this about?", [], "answered", {"variety": "BG 352"})
    assert checks["status"][0] is False
    assert checks["memory"][0] is False
    checks = deterministic_checks(item, "Which field is this about?", [], "needs_clarification", {"variety": "BG 300"})
    assert checks["status"][0] and checks["memory"][0]
