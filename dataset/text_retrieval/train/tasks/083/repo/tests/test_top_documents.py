import math

import pytest

from lantern.index import InvertedIndex


def build_index():
    index = InvertedIndex()
    index.add("d1", "The river bank flooded the river road")  # river x2, bank, flooded, road
    index.add("d2", "Bank fees and bank loans")                # bank x2, fees, loans
    index.add("d3", "A quiet river")                           # quiet, river
    index.add("d4", "Loans for students")                      # loans, students
    return index


def ids(hits):
    return [hit.doc_id for hit in hits]


def scores(hits):
    return [hit.score for hit in hits]


def test_single_term_uses_project_bm25_weighting():
    hits = build_index().top_documents(["bank"])
    assert ids(hits) == ["d2", "d1"]
    # idf = ln(5 / 2.5); avg length = 13 / 4
    assert scores(hits) == pytest.approx([0.934742, 0.580600], abs=1e-5)


def test_document_matching_several_terms_sums_weights_and_records_terms():
    hits = build_index().top_documents(["bank", "loans"])
    assert ids(hits) == ["d2", "d4", "d1"]
    assert scores(hits) == pytest.approx([1.574722, 0.804546, 0.580600], abs=1e-5)
    assert [hit.terms for hit in hits] == [
        frozenset({"bank", "loans"}), frozenset({"loans"}), frozenset({"bank"})]


def test_repeated_and_unknown_query_terms_do_not_change_the_ranking():
    hits = build_index().top_documents(["river", "river", "zebra"])
    assert ids(hits) == ["d1", "d3"]
    assert scores(hits) == pytest.approx([0.869779, 0.804546], abs=1e-5)
    assert all(hit.terms == frozenset({"river"}) for hit in hits)


def test_k_keeps_only_the_best_hits():
    hits = build_index().top_documents(["bank", "loans"], k=2)
    assert ids(hits) == ["d2", "d4"]


def test_equal_scores_are_ordered_by_document_id():
    index = InvertedIndex()
    index.add("b", "solar wind")
    index.add("a", "wind solar")
    index.add("c", "tidal power")
    hits = index.top_documents(["wind"])
    assert ids(hits) == ["a", "b"]
    assert scores(hits) == pytest.approx([math.log(1.6), math.log(1.6)], abs=1e-9)


def test_search_ranks_free_text_queries():
    hits = build_index().search("BANK loans!", k=1)
    assert ids(hits) == ["d2"]
    assert hits[0].score == pytest.approx(1.574722, abs=1e-5)


def test_no_match_or_empty_index_gives_no_hits():
    assert build_index().top_documents(["zebra"]) == []
    assert build_index().top_documents([]) == []
    assert InvertedIndex().top_documents(["bank"]) == []


def test_k_below_one_is_rejected():
    with pytest.raises(ValueError):
        build_index().top_documents(["bank"], k=0)
