import pytest

from brevity.segments import Segment


def test_counts_clipped_matches_and_totals_per_order():
    segment = Segment.from_text("the cat sat on the mat", ["the cat is on the mat"])
    assert segment.ngram_stats() == ([5, 3, 1, 0], [6, 5, 4, 3], 6, 6)


def test_repeats_are_clipped_by_the_best_single_reference():
    segment = Segment.from_text("the the the the", ["the cat the", "a the dog"])
    assert segment.ngram_stats(max_order=2) == ([2, 0], [4, 3], 4, 3)


def test_reference_length_tie_goes_to_the_shorter_reference():
    segment = Segment.from_text("a b c d e", ["a b c d e f", "a b c d"])
    assert segment.ngram_stats(max_order=1) == ([5], [5], 5, 4)


def test_closest_reference_length_is_used():
    segment = Segment.from_text("x y z w v", ["x y", "x y z w", "a b c d e f g h i"])
    assert segment.ngram_stats(max_order=1) == ([4], [5], 5, 4)


def test_orders_longer_than_the_hypothesis_have_zero_totals():
    segment = Segment.from_text("hello world", ["hello there world"])
    assert segment.ngram_stats(max_order=3) == ([2, 0, 0], [2, 1, 0], 2, 3)


def test_invalid_arguments_raise_value_error():
    with pytest.raises(ValueError):
        Segment(("a",), ()).ngram_stats()
    with pytest.raises(ValueError):
        Segment.from_text("a", ["a"]).ngram_stats(max_order=0)
