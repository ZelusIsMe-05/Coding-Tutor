from datetime import datetime, timedelta

import pytest

from freshet.index import ClockSkewError, RecencyIndex

NOW = datetime(2024, 3, 10, 12, 0)


def make_index():
    index = RecencyIndex()
    index.add("d1", "Café prices rise again", datetime(2024, 3, 9, 8, 0))
    index.add("d2", "New cafe opens downtown", datetime(2024, 3, 3, 12, 0))
    index.add("d3", "Cafe chain closes", datetime(2024, 3, 3, 11, 59))
    index.add("d4", "Tea or CAFÉ?", datetime(2024, 3, 9, 8, 0))
    index.add("d5", "Weather report", datetime(2024, 3, 11, 9, 0))
    return index


def test_matches_are_newest_first_with_ties_by_id():
    assert make_index().fresh_matches("cafe", NOW) == ["d1", "d4", "d2"]


def test_query_term_is_folded_like_indexed_text():
    assert make_index().fresh_matches("CAFÉ", NOW) == ["d1", "d4", "d2"]


def test_window_start_is_inclusive():
    index = make_index()
    assert index.fresh_matches("cafe", NOW, window=timedelta(days=7, minutes=1)) == ["d1", "d4", "d2", "d3"]
    assert index.fresh_matches("cafe", NOW, window=timedelta(days=6)) == ["d1", "d4"]


def test_matching_document_dated_after_now_raises_clock_skew():
    index = make_index()
    index.add("d6", "Cafe news from the future", datetime(2024, 3, 10, 12, 1))
    with pytest.raises(ClockSkewError):
        index.fresh_matches("cafe", NOW)


def test_future_documents_without_the_term_are_not_checked():
    index = make_index()
    assert index.fresh_matches("prices", NOW) == ["d1"]
    assert index.fresh_matches("weather", datetime(2024, 3, 11, 9, 0)) == ["d5"]


def test_non_positive_window_raises_value_error():
    index = make_index()
    with pytest.raises(ValueError):
        index.fresh_matches("cafe", NOW, window=timedelta(0))
    with pytest.raises(ValueError):
        index.fresh_matches("cafe", NOW, window=timedelta(hours=-1))


def test_unknown_term_gives_empty_list():
    assert make_index().fresh_matches("bakery", NOW) == []
