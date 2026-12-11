import pytest

from twinword.search import NameHit, search_names


def test_hits_are_ranked_by_transcription_aware_distance():
    hits = search_names("Brown", ["Braun", "Brawn", "Crown", "Brown", "Bruno"])
    assert hits == [
        NameHit("Brown", 0.0, True),
        NameHit("Brawn", 0.25, True),
        NameHit("Crown", 1.0, False),
    ]


def test_threshold_is_given_in_edits():
    hits = search_names("Janson", ["Ianson", "Jauson", "Iauson", "Hanson", "Jansen"], max_edits=0.5)
    assert hits == [
        NameHit("Ianson", 0.25, False),
        NameHit("Jauson", 0.25, False),
        NameHit("Iauson", 0.5, False),
    ]


def test_names_that_sound_alike_win_distance_ties():
    hits = search_names("Wright", ["Fright", "Bright", "Right"])
    assert hits == [
        NameHit("Right", 1.0, True),
        NameHit("Bright", 1.0, False),
        NameHit("Fright", 1.0, False),
    ]


def test_case_is_ignored_and_repeated_names_are_reported_once():
    hits = search_names("BROWN", ["Brawn", "Brown", "Brawn"])
    assert hits == [NameHit("Brown", 0.0, True), NameHit("Brawn", 0.25, True)]


def test_no_close_name_gives_empty_list():
    assert search_names("Zyx", ["Brown", "Brawn"]) == []


def test_negative_budget_is_rejected():
    with pytest.raises(ValueError):
        search_names("Brown", ["Brown"], max_edits=-0.25)
