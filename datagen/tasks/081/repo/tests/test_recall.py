from datetime import datetime, timedelta

import pytest

from doppel.history import QueryLog

NOW = datetime(2026, 3, 10, 12, 0)


def test_closer_queries_come_first():
    log = QueryLog()
    log.record("python tutorial", NOW - timedelta(days=5))
    log.record("python tutorials", NOW - timedelta(hours=1))
    log.record("pyhton tutorial", NOW - timedelta(days=3))
    log.record("java tutorial", NOW - timedelta(hours=2))
    assert log.recall("python tutorial", NOW) == ["python tutorial", "python tutorials", "pyhton tutorial"]


def test_adjacent_swap_is_one_edit_and_case_is_ignored():
    log = QueryLog()
    log.record("receive", NOW - timedelta(hours=1))
    log.record("Weird", NOW - timedelta(hours=2))
    assert log.recall("recieve", NOW, max_distance=1) == ["receive"]
    assert log.recall("wierd", NOW, max_distance=1) == ["Weird"]
    assert log.recall("weird", NOW, max_distance=0) == ["Weird"]


def test_only_queries_inside_the_window_are_recalled():
    log = QueryLog(window=timedelta(hours=12))
    log.record("cat", NOW - timedelta(hours=13))
    log.record("cap", NOW - timedelta(hours=12))
    log.record("car", NOW - timedelta(hours=1))
    log.record("can", NOW + timedelta(minutes=1))
    assert log.recall("cat", NOW, max_distance=1) == ["cap", "car"]


def test_same_day_ties_prefer_the_longer_query():
    log = QueryLog()
    log.record("color", NOW - timedelta(hours=1))
    log.record("colours", NOW - timedelta(hours=20))
    assert log.recall("colour", NOW, max_distance=1) == ["colours", "color"]


def test_a_fresher_day_beats_a_longer_query():
    log = QueryLog()
    log.record("colours", NOW - timedelta(hours=30))
    log.record("color", NOW - timedelta(hours=2))
    assert log.recall("colour", NOW, max_distance=1) == ["color", "colours"]


def test_repeated_query_appears_once_aged_from_its_latest_use():
    log = QueryLog()
    log.record("colours", NOW - timedelta(days=3))
    log.record("color", NOW - timedelta(hours=5))
    log.record("colours", NOW - timedelta(hours=2))
    assert log.recall("colour", NOW, max_distance=1) == ["colours", "color"]


def test_negative_max_distance_is_rejected():
    log = QueryLog()
    log.record("color", NOW)
    with pytest.raises(ValueError):
        log.recall("color", NOW, max_distance=-1)
