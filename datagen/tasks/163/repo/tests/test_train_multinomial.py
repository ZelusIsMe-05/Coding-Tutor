import math

import pytest

from bagful.errors import EmptyClassError, TrainingError
from bagful.naive_bayes import train_multinomial

DOCS = [["cheap", "pills", "cheap"], ["meeting", "today"], ["cheap", "meeting"]]
LABELS = ["spam", "ham", "spam"]


def test_log_priors_follow_document_share_in_sorted_class_order():
    priors, _ = train_multinomial(DOCS, LABELS)
    assert list(priors) == ["ham", "spam"]
    assert priors == pytest.approx({"ham": math.log(1 / 3), "spam": math.log(2 / 3)})


def test_likelihoods_are_smoothed_over_the_shared_vocabulary():
    _, likelihoods = train_multinomial(DOCS, LABELS)
    assert likelihoods["ham"] == pytest.approx({
        "cheap": math.log(1 / 6),
        "meeting": math.log(2 / 6),
        "pills": math.log(1 / 6),
        "today": math.log(2 / 6),
    })
    assert likelihoods["spam"] == pytest.approx({
        "cheap": math.log(4 / 9),
        "meeting": math.log(2 / 9),
        "pills": math.log(2 / 9),
        "today": math.log(1 / 9),
    })


def test_alpha_controls_the_smoothing():
    _, likelihoods = train_multinomial(DOCS, LABELS, alpha=0.5)
    assert likelihoods["ham"]["cheap"] == pytest.approx(math.log(0.5 / 4))
    assert likelihoods["ham"]["meeting"] == pytest.approx(math.log(1.5 / 4))
    assert likelihoods["spam"]["cheap"] == pytest.approx(math.log(3.5 / 7))
    assert likelihoods["spam"]["today"] == pytest.approx(math.log(0.5 / 7))


def test_explicit_class_order_is_kept():
    priors, likelihoods = train_multinomial(DOCS, LABELS, classes=["spam", "ham"])
    assert list(priors) == ["spam", "ham"]
    assert list(likelihoods) == ["spam", "ham"]


def test_requested_class_without_documents_raises_empty_class_error():
    with pytest.raises(EmptyClassError) as excinfo:
        train_multinomial(DOCS, LABELS, classes=["ham", "promo", "spam", "news"])
    assert excinfo.value.label == "promo"
    assert isinstance(excinfo.value, TrainingError)


def test_label_outside_requested_classes_is_a_value_error():
    with pytest.raises(ValueError):
        train_multinomial(DOCS, LABELS, classes=["spam"])


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        train_multinomial(DOCS, LABELS[:2])
    with pytest.raises(ValueError):
        train_multinomial([], [])
    with pytest.raises(ValueError):
        train_multinomial(DOCS, LABELS, alpha=0)
