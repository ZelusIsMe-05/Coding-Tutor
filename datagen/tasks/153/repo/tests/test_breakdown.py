import pytest

from pollster.checks import ReportInputError
from pollster.labels import ABSTAIN
from pollster.report import LabelScore, label_breakdown


def test_rows_hold_rounded_scores_and_counts():
    gold = ["sports", "politics", "sports", "tech", "sports", "politics"]
    predicted = ["sports", "sports", "sports", "tech", "politics", "politics"]
    assert label_breakdown(gold, predicted) == [
        LabelScore("tech", 1.0, 1.0, 1.0, 1, 1),
        LabelScore("sports", 0.6667, 0.6667, 0.6667, 3, 3),
        LabelScore("politics", 0.5, 0.5, 0.5, 2, 2),
    ]


def test_label_spellings_are_merged_into_one_label():
    gold = ["Sci-Fi", "drama", "sci fi", "Drama "]
    predicted = ["sci_fi", "Sci-Fi", "SCI  FI", "drama"]
    assert label_breakdown(gold, predicted) == [
        LabelScore("sci_fi", 0.6667, 1.0, 0.8, 2, 3),
        LabelScore("drama", 1.0, 0.5, 0.6667, 2, 1),
    ]


def test_abstentions_lower_recall_without_a_row_of_their_own():
    gold = ["spam", "spam", "ham", "ham"]
    predicted = ["spam", ABSTAIN, "ham", "spam"]
    assert label_breakdown(gold, predicted) == [
        LabelScore("ham", 1.0, 0.5, 0.6667, 2, 1),
        LabelScore("spam", 0.5, 0.5, 0.5, 2, 2),
    ]


def test_rows_are_ordered_by_f1_then_gold_count_then_label():
    gold = ["news", "blog", "blog", "ads", "forum", "forum", "promo"]
    predicted = ["news", "blog", "blog", "ads", "forum", "forum", "news"]
    rows = label_breakdown(gold, predicted)
    assert [row.label for row in rows] == ["blog", "forum", "ads", "news", "promo"]
    assert rows[3] == LabelScore("news", 0.5, 1.0, 0.6667, 1, 2)
    assert rows[4] == LabelScore("promo", 0.0, 0.0, 0.0, 1, 0)


def test_min_support_drops_rarely_seen_labels():
    gold = ["billing", "billing", "billing", "refund", "refund", "fraud"]
    predicted = ["billing", "billing", "refund", "refund", "refund", "chargeback"]
    everything = label_breakdown(gold, predicted)
    assert [row.label for row in everything] == ["billing", "refund", "fraud", "chargeback"]
    assert everything[3] == LabelScore("chargeback", 0.0, 0.0, 0.0, 0, 1)
    assert label_breakdown(gold, predicted, min_support=2) == [
        LabelScore("billing", 1.0, 0.6667, 0.8, 3, 2),
        LabelScore("refund", 0.6667, 1.0, 0.8, 2, 3),
    ]


def test_length_mismatch_reports_its_code_and_message():
    with pytest.raises(ReportInputError) as excinfo:
        label_breakdown(["spam", "ham", "spam"], ["spam", "ham"])
    assert excinfo.value.code == "LENGTH_MISMATCH"
    assert str(excinfo.value) == "[LENGTH_MISMATCH] 3 gold labels but 2 predictions"


def test_empty_input_is_rejected_with_its_code():
    with pytest.raises(ReportInputError) as excinfo:
        label_breakdown([], [])
    assert excinfo.value.code == "EMPTY_INPUT"


def test_non_string_label_is_rejected_with_its_position():
    with pytest.raises(ReportInputError) as excinfo:
        label_breakdown(["spam", "ham"], ["spam", None])
    assert excinfo.value.code == "BAD_LABEL"
    assert str(excinfo.value) == "[BAD_LABEL] predicted label at position 1 is not a non-empty string"
