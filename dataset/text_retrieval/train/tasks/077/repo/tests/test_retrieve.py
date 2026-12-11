import math

import pytest

from beacon.index import InvertedIndex
from beacon.scoring import retrieve

DOCS = {
    "d1": "The cat sat on the mat",
    "d2": "Cats chase mice, cats nap, a cat purrs",
    "d3": "A dog and a cat",
    "d4": "Dogs bark at the mailman",
}

# 4 documents; "cat" occurs in 3 of them (3 times in d2), "dog" in 2.
CAT_IDF = math.log(1 + 4 / 3)
DOG_IDF = math.log(1 + 4 / 2)


def make_index():
    return InvertedIndex.from_docs(DOCS)


def pairs(hits):
    return [(hit.doc_id, hit.score) for hit in hits]


def test_hits_are_scored_with_log_tf_and_smoothed_idf():
    hits = retrieve(make_index(), "cats")
    assert pairs(hits) == [
        ("d2", pytest.approx((1 + math.log2(3)) * CAT_IDF)),
        ("d1", pytest.approx(CAT_IDF)),
        ("d3", pytest.approx(CAT_IDF)),
    ]


def test_every_content_term_of_the_query_must_occur_in_a_hit():
    hits = retrieve(make_index(), "the Dogs and cats")
    assert pairs(hits) == [("d3", pytest.approx(DOG_IDF + CAT_IDF))]


def test_ties_are_broken_by_document_id_and_k_truncates():
    hits = retrieve(make_index(), "cat", k=2)
    assert [hit.doc_id for hit in hits] == ["d2", "d1"]


def test_repeated_query_terms_count_once():
    index = make_index()
    assert retrieve(index, "cat cats CAT") == retrieve(index, "cat")


def test_queries_without_matching_documents_return_nothing():
    index = make_index()
    assert retrieve(index, "the and of") == []
    assert retrieve(index, "unicorns cat") == []


def test_k_below_one_is_rejected():
    with pytest.raises(ValueError):
        retrieve(make_index(), "cat", k=0)
