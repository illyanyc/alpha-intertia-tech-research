"""Citation extraction gaps behind G-2 epoch 20261211T192530Z-49b43e's 12 blocking citations."""

from research.citations.extract import extract, ids_in_text
from research.models import (
    Objection,
    ProductPath,
    RefereeReport,
)

KNOWN = {"gridbench-ai-load-models#1", "gridbench-ai-load-models#3", "gridbench-storage-specs#2",
         "wmbench-ai-load-models#1", "openalex:W1#2"}


def test_a_pack_card_cited_without_its_pack_prefix_resolves_when_unambiguous():
    text = "Swing A = s P (ai-load-models#3); response check (storage-specs#2)."
    assert ids_in_text(text, KNOWN) == ["gridbench-ai-load-models#3", "gridbench-storage-specs#2"]
    # two packs share "ai-load-models#1": the short form is ambiguous and is not guessed
    assert ids_in_text("harmonics (ai-load-models#1)", KNOWN) == []
    assert ids_in_text("see gridbench-ai-load-models#1", KNOWN) == ["gridbench-ai-load-models#1"]


def test_work_referee_targets_notebook_and_path_are_not_evidence_ids():
    report = RefereeReport(verdict="major", summary="s", artifact="work", referee="validator_work", model="m",
                           family="f", author_model="a", author_family="g",
                           objections=[Objection(target="notebook", text="t"), Objection(target="path", text="t"),
                                       Objection(target="step:2", text="t"), Objection(target="openalex:W1#2", text="t")])
    assert extract(report).refs == ["openalex:W1#2"]


def test_an_already_exists_entry_saying_nothing_exists_names_no_source():
    path = ProductPath(refused=False, artifact="notebook", already_exists=[
        "No patent, chip, battery prototype or harmonic-cancellation controller demonstrating this mechanism is "
        "in the pack."], next_experiment="n", claims_refused=[], who_it_is_for="w", risks=[])
    ex = extract(path, hits={"openalex:W1#2": None})
    assert ex.issues == [] and ex.claims == []
