import math

import pytest

from ferret.ranking import Ranker

DOCS = [
    "The cat sat on the mat",       # 0: cat, sat, mat
    "Cats chase cats and dogs",     # 1: cat x2, chase, dog
    "A dog barked at the mailman",  # 2: dog, barked, mailman
    "Stories about puppies",        # 3: story, about, puppy
]

# Weights worked out by hand for a 4-document collection where the term occurs in 2 documents.
W_TF1 = 1 * (math.log(5 / 3) + 1)
W_TF2 = (1 + math.log(2)) * (math.log(5 / 3) + 1)


def make_ranker():
    return Ranker.from_texts(DOCS)


def test_query_is_analyzed_like_the_documents():
    hits = make_ranker().rank("The CATS!")
    assert [doc_id for doc_id, _ in hits] == [1, 0]


def test_scores_use_term_frequency_from_impact_ordered_postings():
    hits = make_ranker().rank("cat")
    assert [doc_id for doc_id, _ in hits] == [1, 0]
    assert [score for _, score in hits] == pytest.approx([W_TF2, W_TF1])


def test_term_in_every_document_still_scores():
    ranker = Ranker.from_texts(["red apple", "red pear", "red plum"])
    hits = ranker.rank("red")
    assert [doc_id for doc_id, _ in hits] == [0, 1, 2]
    assert [score for _, score in hits] == pytest.approx([1.0, 1.0, 1.0])


def test_terms_add_up_and_ties_go_to_smaller_id():
    hits = make_ranker().rank("cat dog")
    assert [doc_id for doc_id, _ in hits] == [1, 0, 2]
    assert [score for _, score in hits] == pytest.approx([W_TF2 + W_TF1, W_TF1, W_TF1])


def test_limit_keeps_the_best_hits():
    hits = make_ranker().rank("cat dog", limit=2)
    assert [doc_id for doc_id, _ in hits] == [1, 0]


def test_repeated_query_terms_count_once():
    ranker = make_ranker()
    assert ranker.rank("cats cat CAT") == ranker.rank("cat")


def test_unmatched_or_stopword_query_returns_nothing():
    ranker = make_ranker()
    assert ranker.rank("the and of") == []
    assert ranker.rank("zebra") == []


def test_non_positive_limit_is_rejected():
    with pytest.raises(ValueError):
        make_ranker().rank("cat", limit=0)
