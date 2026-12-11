import json

import pytest

from umpire.review import review_queue


def export(doc, spans, annotator="ann"):
    return json.dumps({
        "doc": doc,
        "annotator": annotator,
        "spans": [{"s": s, "e": e, "tag": tag} for s, e, tag in spans],
    })


def test_clashes_are_listed_before_one_sided_spans():
    first = export("d1", [(0, 4, "PER"), (10, 15, "LOC")], "kim")
    second = export("d1", [(10, 15, "ORG")], "ravi")
    queue = json.loads(review_queue(first, second))
    assert queue == {
        "doc": "d1",
        "total": 2,
        "disputes": [
            {"start": 10, "end": 15, "kind": "clash", "labels": ["LOC", "ORG"]},
            {"start": 0, "end": 4, "kind": "missing", "labels": ["PER", None]},
        ],
    }


def test_spans_starting_together_put_the_longer_one_first():
    first = export("d2", [(3, 5, "PER"), (3, 12, "ORG")])
    second = export("d2", [(8, 9, "LOC")])
    queue = json.loads(review_queue(first, second))
    assert queue["disputes"] == [
        {"start": 3, "end": 12, "kind": "missing", "labels": ["ORG", None]},
        {"start": 3, "end": 5, "kind": "missing", "labels": ["PER", None]},
        {"start": 8, "end": 9, "kind": "missing", "labels": [None, "LOC"]},
    ]


def test_labels_differing_only_in_case_agree():
    first = export("d3", [(0, 3, "per"), (5, 8, "Loc")])
    second = export("d3", [(0, 3, "PER"), (5, 8, "org")])
    queue = json.loads(review_queue(first, second))
    assert queue == {
        "doc": "d3",
        "total": 1,
        "disputes": [{"start": 5, "end": 8, "kind": "clash", "labels": ["LOC", "ORG"]}],
    }


def test_limit_keeps_the_most_urgent_disputes_and_reports_the_total():
    first = export("d4", [(0, 2, "PER"), (4, 6, "PER"), (9, 11, "LOC")])
    second = export("d4", [(4, 6, "ORG"), (9, 11, "ORG")])
    queue = json.loads(review_queue(first, second, limit=2))
    assert queue["total"] == 3
    assert queue["disputes"] == [
        {"start": 4, "end": 6, "kind": "clash", "labels": ["PER", "ORG"]},
        {"start": 9, "end": 11, "kind": "clash", "labels": ["LOC", "ORG"]},
    ]


def test_matching_annotations_give_an_empty_queue():
    first = export("d5", [(2, 7, "MISC")])
    second = export("d5", [(2, 7, "misc")])
    assert json.loads(review_queue(first, second)) == {"doc": "d5", "total": 0, "disputes": []}


def test_exports_of_different_documents_are_rejected():
    with pytest.raises(ValueError):
        review_queue(export("d6", []), export("d7", []))


def test_limit_below_one_is_rejected():
    first = export("d8", [(0, 1, "PER")])
    with pytest.raises(ValueError):
        review_queue(first, first, limit=0)
