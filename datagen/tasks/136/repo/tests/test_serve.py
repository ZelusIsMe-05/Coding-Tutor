import pytest

from scoutlex.index import BM25Index, serve


def make_index(docs, exposure=None):
    index = BM25Index(exposure=exposure)
    for doc_id, text in docs:
        index.add(doc_id, text)
    return index


TWINS = [
    ("r1", "Fresh apple juice"),
    ("r2", "Fresh apple juice"),
    ("r3", "Fresh apple juice"),
    ("p1", "Pear tart"),
]


def test_results_follow_bm25_ranking():
    index = make_index([
        ("a1", "apple pie, apple tart"),
        ("a2", "Apple juice"),
        ("a3", "pear juice"),
    ])
    assert serve(index, "Apple juice") == ["a2", "a1", "a3"]


def test_equally_relevant_documents_rotate_between_calls():
    index = make_index(TWINS)
    assert serve(index, "apple", k=2) == ["r1", "r2"]
    assert serve(index, "apple", k=2) == ["r3", "r1"]
    assert serve(index, "apple", k=2) == ["r2", "r3"]


def test_rotation_never_overrides_a_higher_score_and_is_reported():
    index = make_index([
        ("b1", "apple apple tart"),
        ("b2", "apple pie crust"),
        ("b3", "apple cake crust"),
    ])
    assert serve(index, "apple", k=2) == ["b1", "b2"]
    assert serve(index, "apple", k=2) == ["b1", "b3"]
    assert index.most_exposed(3) == [("b1", 2), ("b2", 1), ("b3", 1)]


def test_exposure_carried_over_from_an_earlier_session_counts():
    index = make_index(TWINS, exposure={"r1": 3, "r2": 1})
    assert serve(index, "apple", k=2) == ["r3", "r2"]
    assert index.most_exposed(3) == [("r1", 3), ("r2", 2), ("r3", 1)]


def test_query_without_matches_records_nothing():
    index = make_index(TWINS)
    assert serve(index, "the banana") == []
    assert index.most_exposed() == []


def test_page_size_below_one_is_rejected():
    index = make_index(TWINS)
    with pytest.raises(ValueError):
        serve(index, "apple", k=0)
