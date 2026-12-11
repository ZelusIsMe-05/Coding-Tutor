import pytest

from fuzzbox.linker import link_mentions
from fuzzbox.memo import DistanceMemo


def test_adjacent_swap_counts_as_a_single_edit():
    memo = DistanceMemo()
    assert link_mentions(["Jhon"], ["John", "Joan"], memo) == {"Jhon": "John"}


def test_every_comparison_is_counted_by_the_memo():
    memo = DistanceMemo()
    links = link_mentions(["Jhon", "JHON", "Mary"], ["John", "Mary"], memo)
    assert links == {"Jhon": "John", "JHON": "John", "Mary": "Mary"}
    assert (memo.misses, memo.hits) == (4, 2)
    assert len(memo) == 4


def test_memo_is_reused_across_calls_in_either_order():
    memo = DistanceMemo()
    assert link_mentions(["mary"], ["Marie"], memo) == {"mary": None}
    assert link_mentions(["Marie"], ["MARY"], memo) == {"Marie": None}
    assert (memo.misses, memo.hits) == (1, 1)


def test_ties_go_to_the_earliest_canonical_name():
    memo = DistanceMemo()
    assert link_mentions(["bat"], ["cat", "hat"], memo, max_ratio=0.5) == {"bat": "cat"}
    assert link_mentions(["bat"], ["hat", "cat"], memo, max_ratio=0.5) == {"bat": "hat"}


def test_ratio_is_taken_over_the_longer_string():
    memo = DistanceMemo()
    assert link_mentions(["ann"], ["Anne"], memo) == {"ann": "Anne"}


def test_unmatched_mentions_and_empty_canon_give_none():
    memo = DistanceMemo()
    assert link_mentions(["Zed", "Jon"], ["John"], memo) == {"Zed": None, "Jon": "John"}
    assert link_mentions(["Zed"], [], memo) == {"Zed": None}
    assert (memo.misses, memo.hits) == (2, 0)


def test_ratio_outside_unit_interval_is_rejected():
    memo = DistanceMemo()
    with pytest.raises(ValueError):
        link_mentions(["Jon"], ["John"], memo, max_ratio=1.5)
    with pytest.raises(ValueError):
        link_mentions(["Jon"], ["John"], memo, max_ratio=-0.1)
