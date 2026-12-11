from seekwell.index import InvertedIndex


def build_index():
    index = InvertedIndex()
    index.add(3, "The city's oldest café")
    index.add(1, "Cafés and teas of the city")
    index.add(2, "Tea, tea and more tea!")
    return index


def test_postings_come_term_by_term_with_ascending_doc_ids():
    index = build_index()
    assert list(index.iter_postings("cafe tea")) == [
        (1, "cafe", 1),
        (3, "cafe", 1),
        (1, "tea", 1),
        (2, "tea", 3),
    ]


def test_query_is_analyzed_like_the_documents():
    index = build_index()
    assert list(index.iter_postings("The CAFÉS of cities")) == [
        (1, "cafe", 1),
        (3, "cafe", 1),
        (1, "city", 1),
        (3, "city", 1),
    ]


def test_repeated_query_terms_are_walked_once():
    index = build_index()
    assert list(index.iter_postings("tea Teas tea")) == [(1, "tea", 1), (2, "tea", 3)]


def test_each_walked_term_counts_one_lookup():
    index = build_index()
    list(index.iter_postings("tea cafes tea"))
    assert index.hot_terms() == [("cafe", 1), ("tea", 1)]
    list(index.iter_postings("Tea"))
    assert index.hot_terms() == [("tea", 2), ("cafe", 1)]


def test_lookups_are_counted_only_for_terms_reached():
    index = build_index()
    walk = index.iter_postings("city tea")
    assert index.hot_terms() == []
    assert next(walk) == (1, "city", 1)
    assert index.hot_terms() == [("city", 1)]
    assert next(walk) == (3, "city", 1)
    assert index.hot_terms() == [("city", 1)]
    assert next(walk) == (1, "tea", 1)
    assert index.hot_terms() == [("city", 1), ("tea", 1)]


def test_unknown_terms_and_stopwords_yield_and_count_nothing():
    index = build_index()
    assert list(index.iter_postings("coffee of the")) == []
    assert list(index.iter_postings("")) == []
    assert index.hot_terms() == []
