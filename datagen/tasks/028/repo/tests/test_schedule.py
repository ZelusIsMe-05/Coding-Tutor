import pytest

from syllabix.pacing import WordTiming, schedule_words


def test_words_follow_each_other_with_gaps():
    assert schedule_words(["hello", "time"]) == [
        WordTiming("hello", 0, 400, 2),
        WordTiming("time", 450, 650, 1),
    ]


def test_syllables_follow_the_project_rules():
    timings = schedule_words(["table", "whale", "people"], frames_per_syllable=20, gap_frames=0)
    assert timings == [
        WordTiming("table", 0, 200, 2),
        WordTiming("whale", 200, 300, 1),
        WordTiming("people", 300, 500, 2),
    ]


def test_tokens_without_letters_are_skipped_and_add_no_gap():
    assert schedule_words(["Well", ",", "OK", "!"]) == [
        WordTiming("Well", 0, 200, 1),
        WordTiming("OK", 250, 450, 1),
    ]


def test_frame_counts_are_converted_to_milliseconds():
    timings = schedule_words(["go", "on"], frames_per_syllable=3, gap_frames=1)
    assert [(t.start_ms, t.end_ms) for t in timings] == [(0, 15), (20, 35)]


def test_timings_are_named_records():
    timing = schedule_words(iter(["rhythm"]))[0]
    assert timing.word == "rhythm"
    assert timing.syllables == 1
    assert timing.start_ms == 0
    assert timing.end_ms == 200


def test_empty_input_gives_no_timings():
    assert schedule_words([]) == []


def test_invalid_frame_counts_are_rejected():
    with pytest.raises(ValueError):
        schedule_words(["hello"], frames_per_syllable=0)
    with pytest.raises(ValueError):
        schedule_words(["hello"], gap_frames=-1)
