from datetime import datetime

import pytest

from sifter.clock import to_ticks
from sifter.recency import Decay, rerank_by_age

NOW = to_ticks(datetime(2024, 3, 10, 12, 0))
PUBLISHED = {
    "fresh": to_ticks(datetime(2024, 3, 10, 12, 0)),       # 0 hours old
    "day_and_half": to_ticks(datetime(2024, 3, 9, 0, 0)),  # 36 hours old
    "three_days": to_ticks(datetime(2024, 3, 7, 12, 0)),   # 72 hours old
    "week": to_ticks(datetime(2024, 3, 3, 12, 0)),         # 168 hours old
    "future": to_ticks(datetime(2024, 3, 10, 18, 0)),      # 6 hours ahead of now
}


def test_scores_halve_once_per_half_life_and_ties_keep_input_order():
    hits = [("three_days", 8.0), ("day_and_half", 6.0), ("fresh", 2.0)]
    result = rerank_by_age(hits, PUBLISHED, NOW)
    assert result == [("day_and_half", 3.0), ("three_days", 2.0), ("fresh", 2.0)]
    assert hits == [("three_days", 8.0), ("day_and_half", 6.0), ("fresh", 2.0)]


def test_profile_decides_the_half_life():
    hits = [("week", 4.0), ("fresh", 1.5)]
    assert rerank_by_age(hits, PUBLISHED, NOW, Decay.WEEKLY) == [("week", 2.0), ("fresh", 1.5)]
    news = rerank_by_age(hits, PUBLISHED, NOW)
    assert [doc_id for doc_id, _ in news] == ["fresh", "week"]
    assert news[1][1] == pytest.approx(0.15749, abs=1e-5)


def test_documents_dated_in_the_future_are_not_boosted():
    hits = [("fresh", 1.0), ("future", 1.0)]
    assert rerank_by_age(hits, PUBLISHED, NOW, Decay.LIVE) == [("fresh", 1.0), ("future", 1.0)]


def test_no_decay_keeps_scores_and_only_sorts():
    hits = [("week", 1.0), ("fresh", 2.0), ("three_days", 1.0)]
    assert rerank_by_age(hits, PUBLISHED, NOW, Decay.NONE) == [
        ("fresh", 2.0), ("week", 1.0), ("three_days", 1.0)]


def test_hits_without_publication_time_keep_their_score():
    hits = [("undated", 1.2), ("day_and_half", 2.0)]
    assert rerank_by_age(hits, PUBLISHED, NOW) == [("undated", 1.2), ("day_and_half", 1.0)]


def test_no_hits_give_an_empty_list():
    assert rerank_by_age([], PUBLISHED, NOW) == []
