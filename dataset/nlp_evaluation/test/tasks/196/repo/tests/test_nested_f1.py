import copy

import pytest

from enfold.nested import nested_span_f1


def span(label, start, end, *children):
    node = {"label": label, "start": start, "end": end}
    if children:
        node["children"] = list(children)
    return node


ZERO = {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_identical_nested_annotations_score_one():
    gold = [span("ORG", 0, 4, span("LOC", 2, 4)), span("PER", 6, 8)]
    assert nested_span_f1(gold, copy.deepcopy(gold)) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_boundary_or_type_errors_earn_partial_credit():
    gold = [span("ORG", 0, 3)]
    half = {"precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert nested_span_f1(gold, [span("ORG", 0, 2)]) == half
    assert nested_span_f1(gold, [span("PER", 0, 3)]) == half
    assert nested_span_f1(gold, [span("PER", 1, 2)]) == ZERO


def test_nested_spans_weigh_less_than_outer_ones():
    gold = [span("ORG", 0, 4, span("LOC", 2, 4))]
    outer_only = nested_span_f1(gold, [span("ORG", 0, 4)])
    assert outer_only["precision"] == 1.0
    assert outer_only["recall"] == pytest.approx(2 / 3)
    assert outer_only["f1"] == pytest.approx(0.8)
    inner_only = nested_span_f1(gold, [span("LOC", 2, 4)])
    assert inner_only["recall"] == pytest.approx(1 / 3)
    assert inner_only["f1"] == pytest.approx(0.5)


def test_children_are_found_at_any_depth():
    gold = [span("ORG", 0, 6, span("ORG", 0, 4, span("PER", 1, 2)))]
    scores = nested_span_f1(gold, [span("PER", 1, 2)])
    assert scores["precision"] == 1.0
    assert scores["recall"] == pytest.approx(1 / 7)
    assert scores["f1"] == pytest.approx(0.25)


def test_empty_sides():
    assert nested_span_f1([], []) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert nested_span_f1([], [span("LOC", 0, 1)]) == ZERO
    assert nested_span_f1([span("LOC", 0, 1)], []) == ZERO


def test_invalid_spans_raise_value_error():
    with pytest.raises(ValueError):
        nested_span_f1([span("ORG", 0, 5, span("LOC", 3, 3))], [])
    with pytest.raises(ValueError):
        nested_span_f1([], [span("ORG", -1, 2)])
