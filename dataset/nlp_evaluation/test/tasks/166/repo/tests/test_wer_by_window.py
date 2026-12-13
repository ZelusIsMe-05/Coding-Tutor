import pytest

from assayer.timeline import WindowScore, wer_by_window

SECOND = 10_000_000  # recognizer ticks per second, written out for readability


def test_utterances_are_grouped_by_the_window_of_their_start():
    utterances = [
        (75 * SECOND, "the cat sat", "the cat sat"),
        (5 * SECOND, "hello world", "hello word"),
        (50 * SECOND, "good morning everyone", "good morning"),
    ]
    assert wer_by_window(utterances) == [
        WindowScore("0:00:00", 5, 1, 1, 0, 40.0),
        WindowScore("0:01:00", 3, 0, 0, 0, 0.0),
    ]


def test_hesitations_punctuation_and_hyphens_are_not_errors():
    utterances = [(2 * SECOND, "Well, it's a long-term plan.", "well uh it's a long term plan")]
    assert wer_by_window(utterances) == [WindowScore("0:00:00", 6, 0, 0, 0, 0.0)]


def test_rate_is_reported_as_a_rounded_percentage():
    utterances = [(SECOND, "one two three", "one two tree")]
    assert wer_by_window(utterances) == [WindowScore("0:00:00", 3, 1, 0, 0, 33.33)]


def test_breakdown_follows_the_weighted_alignment():
    utterances = [(SECOND, "black cat", "cat sat")]
    assert wer_by_window(utterances) == [WindowScore("0:00:00", 2, 0, 1, 1, 100.0)]


def test_window_without_reference_words_has_no_rate():
    utterances = [(10 * SECOND, "um", "okay"), (70 * SECOND, "yes", "yes")]
    assert wer_by_window(utterances) == [
        WindowScore("0:00:00", 0, 0, 0, 1, None),
        WindowScore("0:01:00", 1, 0, 0, 0, 0.0),
    ]


def test_window_width_and_hour_labels():
    utterances = [
        (7800 * SECOND, "see you tomorrow", "see you to borrow"),
        (2700 * SECOND, "next slide please", "next slide please"),
    ]
    assert wer_by_window(utterances, window_s=1800) == [
        WindowScore("0:30:00", 3, 0, 0, 0, 0.0),
        WindowScore("2:00:00", 3, 1, 0, 1, 66.67),
    ]


def test_empty_input_and_bad_window():
    assert wer_by_window([]) == []
    with pytest.raises(ValueError):
        wer_by_window([(0, "a", "a")], window_s=0)
