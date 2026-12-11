import pytest

from posterior.model import InputRejected, NaiveBayes

TRAIN_TEXTS = [
    "goal match striker",
    "match goal referee",
    "vote senate bill",
    "senate election vote",
    "cpu chip silicon",
    "chip memory cpu",
]
TRAIN_LABELS = ["sports", "sports", "politics", "politics", "tech", "tech"]


def make_model():
    return NaiveBayes().fit(TRAIN_TEXTS, TRAIN_LABELS)


def test_report_has_accuracy_and_macro_scores():
    report = make_model().evaluate(
        ["goal striker", "vote bill", "senate vote goal", "cpu memory"],
        ["sports", "politics", "sports", "tech"],
    )
    assert set(report) == {"accuracy", "macro_precision", "macro_recall", "macro_f1"}
    assert report["accuracy"] == pytest.approx(0.75)
    assert report["macro_precision"] == pytest.approx(2.5 / 3)
    assert report["macro_recall"] == pytest.approx(2.5 / 3)
    assert report["macro_f1"] == pytest.approx(7 / 9)


def test_macro_average_covers_every_trained_label():
    report = make_model().evaluate(
        ["goal striker", "vote bill", "senate vote goal"],
        ["sports", "politics", "sports"],
    )
    assert report["accuracy"] == pytest.approx(2 / 3)
    assert report["macro_precision"] == pytest.approx(0.5)
    assert report["macro_recall"] == pytest.approx(0.5)
    assert report["macro_f1"] == pytest.approx(4 / 9)


def test_precision_and_recall_are_averaged_separately():
    report = make_model().evaluate(["senate vote goal", "goal striker"], ["sports", "sports"])
    assert report["accuracy"] == pytest.approx(0.5)
    assert report["macro_precision"] == pytest.approx(1 / 3)
    assert report["macro_recall"] == pytest.approx(1 / 6)
    assert report["macro_f1"] == pytest.approx(2 / 9)


def test_length_mismatch_is_rejected_with_its_code():
    with pytest.raises(InputRejected) as excinfo:
        make_model().evaluate(["goal striker", "vote bill"], ["sports"])
    assert excinfo.value.code == "NB-LENGTH"


def test_unknown_gold_label_is_rejected_with_its_code():
    with pytest.raises(InputRejected) as excinfo:
        make_model().evaluate(["goal striker", "cpu memory"], ["sports", "weather"])
    assert excinfo.value.code == "NB-LABEL"
    assert "weather" in str(excinfo.value)


def test_empty_evaluation_set_is_rejected_with_its_code():
    with pytest.raises(InputRejected) as excinfo:
        make_model().evaluate([], [])
    assert excinfo.value.code == "NB-EMPTY"


def test_unfitted_model_cannot_be_evaluated():
    with pytest.raises(InputRejected) as excinfo:
        NaiveBayes().evaluate(["goal striker"], ["sports"])
    assert excinfo.value.code == "NB-UNFIT"
