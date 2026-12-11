from datetime import datetime, timedelta

import pytest

from archivo.timeline import DatedIndex


def build_index():
    index = DatedIndex()
    index.add("n1", "Storm hits the coast. Storm warning issued.", datetime(2024, 3, 1, 9, 0))
    index.add("n2", "Calm after the storm", datetime(2024, 3, 2, 18, 30))
    index.add("n3", "Storm, storm and more storm", datetime(2024, 3, 4, 0, 0))
    index.add("n4", "Sunny weekend ahead", datetime(2024, 3, 4, 12, 0))
    index.add("n5", "Another storm brewing", datetime(2024, 3, 5, 23, 59))
    return index


def test_daily_buckets_sum_occurrences_oldest_first():
    index = build_index()
    timeline = index.term_timeline("storm", datetime(2024, 3, 6), timedelta(days=1), 5)
    # n3 is published exactly on the 3/4 boundary, so it lands in the fourth bucket.
    assert timeline == [2, 1, 0, 3, 1]


def test_document_published_at_end_is_outside_the_window():
    index = build_index()
    assert index.term_timeline("storm", datetime(2024, 3, 4), timedelta(days=1), 3) == [2, 1, 0]


def test_sub_day_buckets():
    index = build_index()
    timeline = index.term_timeline("storm", datetime(2024, 3, 3), timedelta(hours=12), 4)
    assert timeline == [2, 0, 0, 1]


def test_default_is_seven_buckets_across_leap_day():
    index = build_index()
    timeline = index.term_timeline("storm", datetime(2024, 3, 6), timedelta(days=1))
    assert timeline == [0, 0, 2, 1, 0, 3, 1]


def test_known_term_outside_window_gives_zeros():
    index = build_index()
    assert index.term_timeline("sunny", datetime(2024, 3, 3), timedelta(days=1), 2) == [0, 0]


def test_unknown_term_raises_the_index_error():
    index = build_index()
    with pytest.raises(DatedIndex.UnknownTerm):
        index.term_timeline("hurricane", datetime(2024, 3, 6), timedelta(days=1), 5)


def test_term_whose_documents_were_pruned_is_unknown():
    index = build_index()
    assert index.prune_before(datetime(2024, 3, 4, 6, 0)) == 3
    with pytest.raises(DatedIndex.UnknownTerm):
        index.term_timeline("calm", datetime(2024, 3, 6), timedelta(days=1), 5)
    assert index.term_timeline("storm", datetime(2024, 3, 6), timedelta(days=1), 5) == [0, 0, 0, 0, 1]


def test_invalid_bucket_arguments_raise_value_error():
    index = build_index()
    with pytest.raises(ValueError):
        index.term_timeline("storm", datetime(2024, 3, 6), timedelta(0), 5)
    with pytest.raises(ValueError):
        index.term_timeline("storm", datetime(2024, 3, 6), timedelta(hours=-1), 5)
    with pytest.raises(ValueError):
        index.term_timeline("storm", datetime(2024, 3, 6), timedelta(days=1), 0)
