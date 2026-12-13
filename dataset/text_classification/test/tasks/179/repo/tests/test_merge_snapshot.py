import json

import pytest

from cubby.bayes import CountingBayes
from cubby.errors import UnknownLabelError


def make_model():
    model = CountingBayes(["spam", "ham"])
    model.observe(["win", "cash", "now"], "spam")
    model.observe(["lunch", "now"], "ham")
    return model


def test_merging_adds_document_and_token_counts():
    target = make_model()
    donor = CountingBayes(["spam", "ham"])
    donor.observe(["cash", "cash"], "spam")
    donor.observe(["win"], "spam")
    donor.observe(["meeting"], "ham")

    assert target.merge_snapshot(donor.to_json()) == 3
    assert target.document_count("spam") == 3
    assert target.document_count("ham") == 2
    assert target.token_count("spam", "cash") == 3
    assert target.token_count("spam", "win") == 2
    assert target.token_count("ham", "meeting") == 1
    assert target.token_count("ham", "now") == 1


def test_merging_into_a_fresh_model_reproduces_the_donor():
    donor = make_model()
    fresh = CountingBayes(["spam", "ham"])
    assert fresh.merge_snapshot(donor.to_json()) == 2
    assert fresh.to_json() == donor.to_json()


def test_merged_counts_change_predictions():
    target = make_model()
    assert target.predict(["cash"]) == "spam"
    donor = CountingBayes(["spam", "ham"])
    donor.observe(["cash", "cash", "cash", "invoice"], "ham")
    target.merge_snapshot(donor.to_json())
    assert target.predict(["cash"]) == "ham"


def test_labels_missing_from_the_snapshot_keep_their_counts():
    target = CountingBayes(["spam", "ham", "promo"])
    target.observe(["sale", "sale"], "promo")
    donor = CountingBayes(["ham"])
    donor.observe(["hello"], "ham")

    assert target.merge_snapshot(donor.to_json()) == 1
    assert target.document_count("promo") == 1
    assert target.token_count("promo", "sale") == 2
    assert target.document_count("ham") == 1


def test_unknown_labels_raise_the_project_error_and_merge_nothing():
    target = make_model()
    before = target.to_json()
    donor = CountingBayes(["spam", "promo", "legal", "ham"])
    donor.observe(["cash"], "spam")
    donor.observe(["sale"], "promo")

    with pytest.raises(UnknownLabelError) as info:
        target.merge_snapshot(donor.to_json())
    assert info.value.labels == ["legal", "promo"]
    assert target.to_json() == before


def test_payloads_without_this_snapshot_kind_are_rejected():
    target = make_model()
    before = target.to_json()
    older = json.dumps({"kind": "cubby.nb-counts/1", "docs": {"spam": 1}, "tokens": {"spam": {"win": 4}}})
    with pytest.raises(ValueError):
        target.merge_snapshot(older)
    untagged = json.dumps({"docs": {"spam": 1}, "tokens": {"spam": {"win": 4}}})
    with pytest.raises(ValueError):
        target.merge_snapshot(untagged)
    with pytest.raises(ValueError):
        target.merge_snapshot(json.dumps([1, 2, 3]))
    assert target.to_json() == before
