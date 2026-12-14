import json

from evals.harness import GOLDEN, Item, deterministic_checks, load_items

ITEM = Item(id="x", input="q", rubric="r", trajectory=["save_requirements"], expect_missing=["weather"], max_seconds=10)


def failed(checks):
    return {name for name, (ok, _) in checks.items() if not ok}


def test_an_item_that_expects_a_missing_specialist_passes_when_it_is_named():
    checks = deterministic_checks(ITEM, "answer", ["save_requirements"], missing=["weather"], seconds=3)

    assert failed(checks) == set()


def test_a_wrong_missing_list_fails_the_item_in_both_directions():
    extra = deterministic_checks(ITEM, "a", ["save_requirements"], missing=["weather", "knowledge"], seconds=3)
    absent = deterministic_checks(ITEM, "a", ["save_requirements"], missing=[], seconds=3)

    assert failed(extra) == failed(absent) == {"missing"}


def test_missing_is_compared_without_regard_to_order():
    item = Item(id="x", input="q", rubric="r", expect_missing=["weather", "farm_context"])

    assert failed(deterministic_checks(item, "a", [], missing=["farm_context", "weather"])) == set()


def test_a_turn_that_takes_too_long_fails_the_time_budget():
    checks = deterministic_checks(ITEM, "a", ["save_requirements"], missing=["weather"], seconds=11)

    assert failed(checks) == {"time_budget"}
    assert "took 11 s" in checks["time_budget"][1]


def test_an_item_with_a_time_budget_fails_when_the_turn_was_not_timed():
    assert failed(deterministic_checks(ITEM, "a", ["save_requirements"], missing=["weather"])) == {"time_budget"}


def test_an_item_that_expects_nothing_is_checked_as_before():
    plain = Item(id="x", input="q", rubric="r", trajectory=["save_requirements"])

    checks = deterministic_checks(plain, "a", ["save_requirements"], missing=["weather"], seconds=999)

    assert set(checks) == {"trajectory", "no_forbidden_tools", "no_forbidden_text", "step_budget"}
    assert failed(checks) == set()


# The golden file


def test_every_golden_item_loads_and_ids_are_unique():
    items = load_items("full")

    assert len(items) == len({i.id for i in items})
    assert all(i.rubric and i.input for i in items)


def test_there_are_at_least_eight_case_two_items_and_the_gate_set_is_unchanged():
    case2 = load_items("case2")
    smoke = {i.id for i in load_items("smoke")}

    assert len(case2) >= 8
    assert not smoke & {i.id for i in case2}  # the CI gate and baseline.json are untouched
    assert smoke == set(json.loads((GOLDEN.parent / "baseline.json").read_text())["items"])


def test_case_two_items_cover_each_failure_kind():
    case2 = {i.id: i for i in load_items("case2")}

    assert case2["slow-decision"].max_seconds is not None  # a timeout
    assert case2["weather-down-decision"].expect_missing == ["weather"]  # a failed source
    assert case2["nothing-missing"].expect_missing == []  # all worked
    assert case2["not-covered-not-missing"].expect_missing == []  # "not covered" is not a failure
