import json

import pytest

from gramjar.counting import count_ngrams
from gramjar.snapshot import decode_snapshot, encode_snapshot


def test_bigram_snapshot_drops_singletons():
    counts = {("of", "the"): 5, ("in", "the"): 2, ("on", "a"): 1, ("to", "a"): 1}
    assert json.loads(encode_snapshot(counts)) == {
        "order": 2,
        "total": 7,
        "counts": {"in\tthe": 2, "of\tthe": 5},
    }


def test_trigrams_use_a_stricter_threshold():
    counts = {("a", "b", "c"): 3, ("b", "c", "d"): 2, ("c", "d", "e"): 1}
    assert json.loads(encode_snapshot(counts)) == {
        "order": 3,
        "total": 3,
        "counts": {"a\tb\tc": 3},
    }


def test_higher_orders_reuse_the_last_threshold():
    counts = {
        ("i", "do", "not", "know"): 4,
        ("do", "not", "know", "why"): 2,
        ("not", "know", "why", "not"): 3,
    }
    assert json.loads(encode_snapshot(counts)) == {
        "order": 4,
        "total": 7,
        "counts": {"i\tdo\tnot\tknow": 4, "not\tknow\twhy\tnot": 3},
    }


def test_unigrams_are_never_pruned():
    counts = {("the",): 3, ("cat",): 1}
    assert json.loads(encode_snapshot(counts)) == {
        "order": 1,
        "total": 4,
        "counts": {"cat": 1, "the": 3},
    }


def test_snapshot_round_trips_through_the_decoder():
    counts = count_ngrams(["the", "cat", "sat", "on", "the", "cat"], 2)
    assert decode_snapshot(encode_snapshot(counts)) == {("the", "cat"): 2}


def test_keys_are_written_in_sorted_order():
    counts = {("zebra", "x"): 4, ("apple", "y"): 3, ("mango", "z"): 5}
    document = json.loads(encode_snapshot(counts))
    assert list(document) == ["counts", "order", "total"]
    assert list(document["counts"]) == ["apple\ty", "mango\tz", "zebra\tx"]


def test_empty_or_mixed_tables_are_rejected():
    with pytest.raises(ValueError):
        encode_snapshot({})
    with pytest.raises(ValueError):
        encode_snapshot({("a",): 2, ("a", "b"): 3})
