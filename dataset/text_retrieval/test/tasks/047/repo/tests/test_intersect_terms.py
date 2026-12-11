import copy

from rummage.boolean import build_postings, intersect_terms

DOCS = {
    4: "The Café opens early on Sundays",
    1: "Anna's café serves crêpes",
    7: "E-mail the cafe owner about crêpes",
    2: "Early trains to the coast",
    9: "Cafés and trains",
}


def make_postings():
    return build_postings(DOCS)


def test_query_terms_are_folded_like_the_documents():
    postings = make_postings()
    assert intersect_terms(postings, ["CAFÉ", "Crêpes"]) == [1, 7]


def test_possessives_and_hyphens_fold_away():
    postings = make_postings()
    assert intersect_terms(postings, ["Anna’s", "cafe"]) == [1]
    assert intersect_terms(postings, ["e-mail", "OWNER"]) == [7]


def test_stop_words_are_ignored_rather_than_unmatched():
    postings = make_postings()
    assert intersect_terms(postings, ["the", "Early", "to"]) == [2, 4]


def test_a_term_missing_from_the_index_empties_the_result():
    postings = make_postings()
    assert intersect_terms(postings, ["cafe", "zebra"]) == []
    assert intersect_terms(postings, ["Cafés", "trains"]) == [9]


def test_query_without_usable_terms_returns_empty_list():
    postings = make_postings()
    assert intersect_terms(postings, ["The", "AND", "--", "'"]) == []
    assert intersect_terms(postings, []) == []


def test_repeated_terms_count_once_and_postings_are_untouched():
    postings = {"cafe": [1, 4, 7], "crepes": [1, 7], "opens": [4], "rare": []}
    snapshot = copy.deepcopy(postings)
    assert intersect_terms(postings, ["crepes", "Crêpes", "cafe", "crepes"]) == [1, 7]
    assert intersect_terms(postings, (term for term in ["opens", "cafe"])) == [4]
    assert intersect_terms(postings, ["cafe", "rare"]) == []
    assert postings == snapshot
