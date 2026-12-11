import math

import pytest

from riffle.engine import SearchEngine

LN2 = math.log(2.0)


def make_engine():
    engine = SearchEngine()
    engine.add("a", "Solar panels with solar")
    engine.add("b", "Solar farms")
    engine.add("c", "Wind farms")
    engine.add("d", "The grid")
    return engine


def test_results_are_ranked_by_bm25_after_analysis():
    engine = make_engine()
    results = engine.search("solar farm")
    assert [doc for doc, _ in results] == ["b", "a", "c"]
    assert [score for _, score in results] == pytest.approx([2 * LN2, LN2 * 4.4 / 3.65, LN2])


def test_stop_words_and_case_are_ignored():
    engine = make_engine()
    results = engine.search("THE Grid", k=5)
    assert [doc for doc, _ in results] == ["d"]
    assert results[0][1] == pytest.approx(math.log(10 / 3) * 2.2 / 1.75)


def test_only_returned_documents_count_as_shown():
    engine = make_engine()
    assert [doc for doc, _ in engine.search("solar farm", k=2)] == ["b", "a"]
    assert engine.times_shown("b") == 1
    assert engine.times_shown("a") == 1
    assert engine.times_shown("c") == 0


def test_equal_scores_prefer_documents_shown_less_often():
    engine = SearchEngine()
    engine.add("x1", "tidal power")
    engine.add("x2", "tidal power")
    engine.add("x3", "wave energy")
    first = [doc for doc, _ in engine.search("tidal", k=1)]
    second = [doc for doc, _ in engine.search("tidal", k=1)]
    third = [doc for doc, _ in engine.search("tidal", k=1)]
    assert (first, second, third) == (["x1"], ["x2"], ["x1"])
    assert engine.times_shown("x1") == 2
    assert engine.times_shown("x2") == 1


def test_new_session_resets_the_tie_order():
    engine = SearchEngine()
    engine.add("x1", "tidal power")
    engine.add("x2", "tidal power")
    engine.search("tidal", k=1)
    engine.new_session()
    assert [doc for doc, _ in engine.search("tidal", k=2)] == ["x1", "x2"]
    assert engine.times_shown("x1") == 1


def test_query_without_matches_returns_nothing_and_records_nothing():
    engine = make_engine()
    assert engine.search("geothermal") == []
    assert [engine.times_shown(doc) for doc in "abcd"] == [0, 0, 0, 0]


def test_non_positive_k_is_rejected():
    engine = make_engine()
    with pytest.raises(ValueError):
        engine.search("solar", k=0)
