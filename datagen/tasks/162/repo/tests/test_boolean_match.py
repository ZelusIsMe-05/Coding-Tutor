import pytest

from querent.boolean import boolean_match
from querent.index import build_index
from querent.validation import QueryError

DOCS = {
    "d1": {"title": "Cats and Dogs", "body": "Stories about pets."},
    "d2": {"title": "Dog training", "body": "A story of patience and treats."},
    "d3": {"title": "Wild cats", "body": "Lions, tigers and other big cats."},
    "d4": {"title": "Gardening", "body": "Growing tomatoes in glass houses."},
}


@pytest.fixture
def index():
    return build_index(DOCS)


def test_required_terms_are_analyzed_and_match_any_field(index):
    assert boolean_match(index, {"must": ["Cats"]}) == [("d1", 0), ("d3", 0)]
    assert boolean_match(index, {"must": ["glass"]}) == [("d4", 0)]


def test_should_terms_alone_rank_by_number_of_matches(index):
    query = {"should": ["dogs", "stories", "Lions"]}
    assert boolean_match(index, query) == [("d1", 2), ("d2", 2), ("d3", 1)]


def test_must_not_removes_documents_and_should_only_boosts(index):
    query = {"must": ["and"], "must_not": ["Tigers"], "should": ["dog", "treats"]}
    assert boolean_match(index, query) == [("d2", 2), ("d1", 1)]


def test_query_without_match_returns_empty_list(index):
    assert boolean_match(index, {"must": ["zebras"], "should": ["cat"]}) == []


def test_unknown_clause_is_reported_with_its_code(index):
    with pytest.raises(QueryError) as excinfo:
        boolean_match(index, {"must": ["cat"], "filter": ["dog"]})
    assert excinfo.value.code == "Q101"


def test_bare_string_clause_is_reported_with_its_code(index):
    with pytest.raises(QueryError) as excinfo:
        boolean_match(index, {"must": "cat"})
    assert excinfo.value.code == "Q102"


def test_query_without_positive_terms_is_reported_with_its_code(index):
    with pytest.raises(QueryError) as excinfo:
        boolean_match(index, {"must_not": ["cat"]})
    assert excinfo.value.code == "Q103"


def test_term_both_required_and_excluded_is_reported_with_its_code(index):
    with pytest.raises(QueryError) as excinfo:
        boolean_match(index, {"must": ["Cats"], "must_not": ["cat"]})
    assert excinfo.value.code == "Q104"
