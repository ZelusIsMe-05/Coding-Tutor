from parallax.matching import best_match, pair_key
from parallax.memo import DistanceMemo


def test_adjacent_swap_counts_as_one_edit():
    memo = DistanceMemo()
    assert best_match("recieve", ["deceive", "receive"], memo) == ("receive", 1)


def test_swap_fits_a_tight_threshold_case_insensitively():
    memo = DistanceMemo()
    assert best_match("Form", ["from"], memo, max_distance=1) == ("from", 1)


def test_each_candidate_is_one_lookup_and_new_distances_are_stored():
    memo = DistanceMemo()
    best_match("colour", ["color", "collar", "colour"], memo)
    assert (memo.hits, memo.misses, len(memo)) == (0, 3, 3)
    assert best_match("COLOUR", ["colour", "color"], memo) == ("colour", 0)
    assert (memo.hits, memo.misses, len(memo)) == (2, 3, 3)


def test_pairs_are_memoized_regardless_of_order():
    memo = DistanceMemo()
    best_match("form", ["from"], memo)
    assert best_match("from", ["form"], memo) == ("form", 1)
    assert (memo.hits, memo.misses, len(memo)) == (1, 1, 1)


def test_distance_already_in_the_memo_is_trusted():
    memo = DistanceMemo()
    memo.keep(pair_key("teh", "the"), 0.5)
    assert best_match("teh", ["tea", "the"], memo) == ("the", 0.5)
    assert (memo.hits, memo.misses) == (1, 1)


def test_ties_keep_the_earliest_candidate():
    memo = DistanceMemo()
    assert best_match("cat", ["hat", "bat", "cut"], memo) == ("hat", 1)


def test_nothing_close_enough_returns_none_but_still_memoizes():
    memo = DistanceMemo()
    assert best_match("zebra", ["apple", "melon"], memo) is None
    assert (memo.misses, len(memo)) == (2, 2)
    assert best_match("zebra", [], memo) is None
