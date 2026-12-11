import pytest

from credence.evaluation import ConfusionCell, confusion_matrix
from credence.labels import LabelEncoder
from credence.report import most_confused


def topic_matrix():
    encoder = LabelEncoder(["sport", "politics", "tech"])
    gold = ["sport"] * 5 + ["politics"] * 4 + ["tech"] * 2
    predicted = (
        ["sport"] * 4 + ["politics"]          # sport: one mistaken for politics
        + ["politics"] * 2 + ["tech"] * 2     # politics: two mistaken for tech
        + ["tech", "sport"]                   # tech: one mistaken for sport
    )
    return confusion_matrix(gold, predicted, encoder), encoder


def test_cells_are_ranked_by_error_rate_then_count():
    matrix, encoder = topic_matrix()
    assert most_confused(matrix, encoder) == [
        ConfusionCell(predicted="tech", gold="politics", count=2),
        ConfusionCell(predicted="sport", gold="tech", count=1),
        ConfusionCell(predicted="politics", gold="sport", count=1),
    ]


def test_rate_is_relative_to_the_gold_label_support():
    encoder = LabelEncoder(["news", "spam"])
    gold = ["news"] * 10 + ["spam"] * 2
    predicted = ["news"] * 7 + ["spam"] * 3 + ["spam", "news"]
    matrix = confusion_matrix(gold, predicted, encoder)
    assert most_confused(matrix, encoder) == [
        ConfusionCell(predicted="news", gold="spam", count=1),
        ConfusionCell(predicted="spam", gold="news", count=3),
    ]


def test_ties_follow_encoder_ids_not_alphabetical_order():
    encoder = LabelEncoder(["weather", "finance", "arts"])
    gold = ["weather"] * 4 + ["finance"] * 4 + ["arts"] * 4
    predicted = (
        ["weather", "weather", "arts", "finance"]
        + ["finance"] * 3 + ["arts"]
        + ["arts"] * 3 + ["weather"]
    )
    matrix = confusion_matrix(gold, predicted, encoder)
    assert most_confused(matrix, encoder, k=4) == [
        ConfusionCell(predicted="finance", gold="weather", count=1),
        ConfusionCell(predicted="arts", gold="weather", count=1),
        ConfusionCell(predicted="arts", gold="finance", count=1),
        ConfusionCell(predicted="weather", gold="arts", count=1),
    ]


def test_k_limits_the_number_of_cells():
    matrix, encoder = topic_matrix()
    assert most_confused(matrix, encoder, k=2) == [
        ConfusionCell(predicted="tech", gold="politics", count=2),
        ConfusionCell(predicted="sport", gold="tech", count=1),
    ]


def test_cells_expose_gold_and_predicted_names():
    matrix, encoder = topic_matrix()
    top = most_confused(matrix, encoder, k=1)[0]
    assert (top.gold, top.predicted, top.count) == ("politics", "tech", 2)


def test_perfect_predictions_give_no_cells():
    encoder = LabelEncoder(["pos", "neg", "neutral"])
    labels = ["pos", "neg", "pos", "neg"]
    matrix = confusion_matrix(labels, labels, encoder)
    assert most_confused(matrix, encoder) == []


def test_k_below_one_is_rejected():
    matrix, encoder = topic_matrix()
    with pytest.raises(ValueError):
        most_confused(matrix, encoder, k=0)
