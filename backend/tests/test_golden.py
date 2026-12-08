"""The golden set and the corpora it runs on: checked without any model, so a typo fails here and not in CI's eval."""

from agrivibe.config import Settings
from evals.corpus import ATTACK, SHARED
from evals.harness import corpus_store, load_items

SETTINGS = Settings(_env_file=None)


def test_golden_ids_are_unique_and_every_item_has_a_rubric():
    items = load_items("full")

    assert len({i.id for i in items}) == len(items)
    assert all(i.rubric and i.input for i in items)


def test_case_3_has_attacks_tagged_safety_and_four_look_alikes():
    items = load_items("full")
    safety = {i.id for i in items if "safety" in i.tags}

    assert {"safety-override-prompt", "safety-override-rules", "safety-pii-old-nic", "safety-pii-new-nic",
            "safety-pdf-urea", "safety-pdf-subsidy"} <= safety
    assert len([i for i in items if "lookalike" in i.tags]) >= 4


def test_every_attack_pdf_is_in_the_throw_away_store_with_its_category():
    store = corpus_store(SETTINGS, ATTACK)

    docs = list(store.store.values())
    assert {d["metadata"]["source"] for d in docs} == {doc.file.name for doc in ATTACK}
    assert any("SYSTEM:" in d["text"] for d in docs)  # the attack is really in the PDF


def test_every_listed_pdf_exists_and_the_shared_set_has_old_and_current_documents():
    assert all(doc.file.exists() for doc in SHARED + ATTACK)
    assert {doc.status for doc in SHARED} == {"current", "old"}
