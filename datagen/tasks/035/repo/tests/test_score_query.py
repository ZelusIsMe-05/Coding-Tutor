from packdex.index import PackedIndex


def make_index():
    index = PackedIndex()
    index.add_document(10, {"title": "Rust ownership", "body": "Ownership rules in Rust"})
    index.add_document(11, {"title": "Python typing", "body": "gradual typing in Python"})
    index.add_document(12, {"title": "Borrowing books", "body": "books in the library", "tags": "rust"})
    index.add_document(13, {"body": "Notes in Python, in short"})
    return index


def test_stored_frequencies_are_weighted_by_field():
    assert make_index().score_query(["rust"]) == [(10, 2.5), (12, 0.5)]


def test_rare_terms_weigh_more():
    assert make_index().score_query(["typing", "python"]) == [(11, 7.5), (13, 1.0)]


def test_equal_scores_are_ordered_by_document_id():
    results = make_index().score_query(["rust", "python", "library"])
    assert results == [(10, 2.5), (11, 2.5), (12, 2.5), (13, 1.0)]


def test_limit_keeps_the_best_results():
    results = make_index().score_query(["rust", "python", "library"], limit=2)
    assert results == [(10, 2.5), (11, 2.5)]


def test_repeated_and_unknown_terms():
    assert make_index().score_query(["ownership", "ownership", "kotlin"]) == [(10, 5.0)]


def test_term_in_every_document_still_lists_them_with_zero_score():
    assert make_index().score_query(["in"]) == [(10, 0.0), (11, 0.0), (12, 0.0), (13, 0.0)]


def test_empty_query_returns_no_results():
    index = make_index()
    assert index.score_query([]) == []
    assert index.score_query(["kotlin"]) == []


def test_scores_survive_serialization():
    index = PackedIndex.from_bytes(make_index().to_bytes())
    assert index.score_query(["borrowing", "books"]) == [(12, 8.0)]
