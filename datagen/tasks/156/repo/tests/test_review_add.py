import pytest

from adjudge.review import ReviewQueue


def test_add_returns_the_word_error_rate():
    queue = ReviewQueue()
    assert queue.add("s1", "the cat sat on the mat", "the cat sat on mat") == 1 / 6


def test_substitutions_insertions_and_deletions_all_count():
    queue = ReviewQueue()
    assert queue.add("s1", "turn the lights off", "turn lights of please") == 0.75


def test_rate_can_exceed_one():
    queue = ReviewQueue()
    assert queue.add("s1", "yes", "yes yes no") == 2.0


def test_worst_segment_is_reviewed_first():
    queue = ReviewQueue()
    queue.add("s1", "the cat sat on the mat", "the cat sat on mat")
    queue.add("s2", "turn the lights off", "turn lights of please")
    queue.add("s3", "hello there", "hello there")
    assert queue.next_segment() == ("s2", 0.75)
    assert queue.next_segment() == ("s1", 1 / 6)
    assert queue.next_segment() == ("s3", 0.0)


def test_equal_rates_prefer_the_longer_reference_then_the_smaller_id():
    queue = ReviewQueue()
    queue.add("a", "one two", "one three")
    queue.add("c", "one two three four", "one five three six")
    queue.add("b", "left right", "left wrong")
    queue.add("d", "red green", "red green")
    assert queue.peek(3) == [("c", 0.5), ("a", 0.5), ("b", 0.5)]


def test_each_added_segment_waits_in_the_queue():
    queue = ReviewQueue()
    assert len(queue) == 0
    queue.add("s1", "good morning", "good evening")
    queue.add("s2", "see you soon", "see you soon")
    assert len(queue) == 2
    queue.next_segment()
    assert len(queue) == 1


def test_empty_reference_is_rejected_and_not_queued():
    queue = ReviewQueue()
    with pytest.raises(ValueError):
        queue.add("s9", "   ", "static noise")
    assert len(queue) == 0
