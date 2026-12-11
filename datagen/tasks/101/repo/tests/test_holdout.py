import pytest

from pigeonhole.errors import SparseLabelError
from pigeonhole.splits import stratified_holdout


def test_labels_are_normalized_before_grouping():
    examples = [
        ("rocket launch delayed", "Sci Fi"),
        ("the striker scored twice", "sport"),
        ("aliens land in ohio", "sci-fi"),
        ("coach resigns", "Sport "),
        ("warp drive explained", "SCI FI"),
        ("league table update", "sport"),
        ("time travel paradox", "sci_fi"),
        ("marathon record", "SPORT"),
        ("android dreams", "Sci-Fi"),
    ]
    train, test = stratified_holdout(examples, test_fraction=0.5)
    assert train == [
        ("rocket launch delayed", "sci_fi"),
        ("the striker scored twice", "sport"),
        ("aliens land in ohio", "sci_fi"),
        ("coach resigns", "sport"),
    ]
    assert test == [
        ("warp drive explained", "sci_fi"),
        ("league table update", "sport"),
        ("time travel paradox", "sci_fi"),
        ("marathon record", "sport"),
        ("android dreams", "sci_fi"),
    ]


def test_half_example_shares_are_rounded_up():
    examples = [(f"n{i}", "news") for i in range(5)] + [(f"s{i}", "sport") for i in range(3)]
    train, test = stratified_holdout(examples, test_fraction=0.5)
    assert train == [("n0", "news"), ("n1", "news"), ("s0", "sport")]
    assert test == [("n2", "news"), ("n3", "news"), ("n4", "news"), ("s1", "sport"), ("s2", "sport")]


def test_every_label_keeps_one_example_on_each_side():
    examples = [(f"a{i}", "ads") for i in range(4)] + [(f"b{i}", "blog") for i in range(3)]
    train, test = stratified_holdout(examples, test_fraction=0.9)
    assert train == [("a0", "ads"), ("b0", "blog")]
    assert len(test) == 5
    train, test = stratified_holdout(examples, test_fraction=0.1)
    assert test == [("a3", "ads"), ("b2", "blog")]


def test_label_with_too_few_examples_raises_sparse_label_error():
    examples = [
        ("rain later", "Weather"),
        ("goal!", "sport"),
        ("sunny spells", "weather"),
        ("match report", "sport"),
        ("cup final", "sport"),
        ("transfer news", "sport"),
    ]
    with pytest.raises(SparseLabelError) as excinfo:
        stratified_holdout(examples, test_fraction=0.25)
    assert excinfo.value.label == "weather"
    assert excinfo.value.count == 2


def test_fraction_outside_open_interval_is_rejected():
    examples = [(f"t{i}", "tech") for i in range(4)]
    with pytest.raises(ValueError):
        stratified_holdout(examples, test_fraction=0.0)
    with pytest.raises(ValueError):
        stratified_holdout(examples, test_fraction=1.0)


def test_empty_input_gives_two_empty_lists():
    assert stratified_holdout([], test_fraction=0.3) == ([], [])
