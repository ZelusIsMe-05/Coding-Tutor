import math

import pytest

from hopper.online import IncrementalBayes

EXAMPLES = [
    ("Win cash now", "spam"),
    ("Cash prize inside", "spam"),
    ("Team lunch now", "ham"),
    ("Lunch with the team", "ham"),
]

ORIGINAL_VOCABULARY = {"win", "cash", "now", "prize", "inside", "team", "lunch"}


def make_model():
    model = IncrementalBayes()
    model.learn_many(EXAMPLES)
    return model


def test_documents_are_retracted_newest_first():
    model = make_model()
    assert model.retract(3) == ["ham", "ham", "spam"]
    assert len(model) == 1
    assert model.doc_counts() == {"spam": 1}
    assert model.labels == ["spam"]
    assert model.vocabulary == {"win", "cash", "now"}


def test_retracting_is_the_same_as_never_learning():
    model = make_model()
    model.learn("Cash bonus for the team", "spam")
    assert model.retract() == ["spam"]
    assert model.vocabulary == ORIGINAL_VOCABULARY
    # spam: 6 counted terms, ham: 5, vocabulary of 7 terms, alpha 0.5; "bonus" is unknown again
    expected = {
        "spam": math.log(2 / 4) + math.log(2.5 / 9.5) + math.log(0.5 / 9.5),
        "ham": math.log(2 / 4) + math.log(0.5 / 8.5) + math.log(2.5 / 8.5),
    }
    assert model.log_scores("cash lunch bonus") == pytest.approx(expected)
    assert model.log_scores("cash lunch bonus") == pytest.approx(make_model().log_scores("cash lunch bonus"))


def test_a_label_disappears_with_its_last_document():
    model = make_model()
    model.learn("Voucher code", "promo")
    assert model.retract() == ["promo"]
    assert model.labels == ["ham", "spam"]
    assert set(model.log_scores("voucher lunch")) == {"ham", "spam"}
    assert model.predict("team lunch") == "ham"


def test_a_document_without_terms_keeps_its_label():
    model = make_model()
    model.learn("The and of", "promo")
    model.learn("Voucher code", "promo")
    assert model.retract() == ["promo"]
    assert model.labels == ["ham", "promo", "spam"]
    assert model.doc_counts() == {"spam": 2, "ham": 2, "promo": 1}
    assert model.vocabulary == ORIGINAL_VOCABULARY
    # promo keeps one document but no counted term: every known term gets alpha / (alpha * 7)
    scores = model.log_scores("lunch")
    assert scores["promo"] == pytest.approx(math.log(1 / 5) + math.log(0.5 / 3.5))


def test_invalid_amounts_are_rejected_without_changes():
    model = make_model()
    with pytest.raises(ValueError):
        model.retract(0)
    with pytest.raises(ValueError):
        model.retract(5)
    assert len(model) == 4
    assert model.vocabulary == ORIGINAL_VOCABULARY
    assert model.retract(4) == ["ham", "ham", "spam", "spam"]
    assert model.labels == []
    assert model.vocabulary == set()
