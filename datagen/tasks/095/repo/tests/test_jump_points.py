import pytest

from cuepoint.track import Cue, SubtitleTrack

MICRODVD = """\
{117}{175}The river was high|that spring.
{1647}{1720}River, river, everywhere a river.

{18750}{18840}{y:i}We crossed the river at dawn.
{93099}{93150}The high river took the bridge.
"""


def make_track():
    return SubtitleTrack.from_microdvd(MICRODVD)


def test_cues_are_ranked_by_occurrences_and_labelled_with_the_player_clock():
    track = make_track()
    assert track.jump_points("river") == ["1:05", "0:04", "12:30", "1:02:03"]


def test_every_query_word_must_occur_in_the_same_cue():
    track = make_track()
    assert track.jump_points("the river") == ["1:02:03", "0:04", "12:30"]


def test_query_is_case_folded_and_ties_go_to_the_earlier_cue():
    track = make_track()
    assert track.jump_points("HIGH river high") == ["0:04", "1:02:03"]


def test_limit_keeps_only_the_best_results():
    track = make_track()
    assert track.jump_points("river", limit=2) == ["1:05", "0:04"]


def test_missing_word_or_empty_query_gives_nothing():
    track = make_track()
    assert track.jump_points("river salmon") == []
    assert track.jump_points("   ") == []


def test_changes_to_the_track_are_searched():
    track = make_track()
    assert track.jump_points("dawn") == ["12:30"]
    track.add_cue(Cue(40, 90, "Dawn, dawn already!"))
    assert track.jump_points("dawn") == ["0:01", "12:30"]
    track.shift(1500)
    assert track.jump_points("dawn") == ["1:01", "13:30"]


def test_non_positive_limit_is_rejected():
    track = make_track()
    with pytest.raises(ValueError):
        track.jump_points("river", limit=0)
