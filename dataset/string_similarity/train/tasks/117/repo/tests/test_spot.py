import pytest

from shibboleth.phonetic import SurnameRoll, UnknownScheme


def test_spelling_variants_are_spotted_with_the_default_scheme():
    roll = SurnameRoll(["Smith", "Taylor", "Brown"])
    note = "Called Smyth and Tyler about the Smit invoice."
    assert roll.spot(note) == [
        ("Smyth", ["Smith"]),
        ("Tyler", ["Taylor"]),
        ("Smit", ["Smith"]),
    ]


def test_skeleton_keeps_the_exact_consonants():
    roll = SurnameRoll(["Rupert", "Philips"])
    assert roll.spot("Robert met Phillips and Rupert") == [
        ("Phillips", ["Philips"]),
        ("Rupert", ["Rupert"]),
    ]


def test_scheme_code_is_resolved_case_insensitively():
    roll = SurnameRoll(["Johnson", "Hartley", "Pike"])
    assert roll.spot("Ask Robson or Bentley.", code="Rim") == [
        ("Robson", ["Johnson"]),
        ("Bentley", ["Hartley"]),
    ]


def test_unknown_scheme_code_raises_unknown_scheme():
    roll = SurnameRoll(["Smith"])
    with pytest.raises(UnknownScheme):
        roll.spot("Smyth", code="sdx")


def test_every_occurrence_lists_all_sound_alikes_in_roll_order():
    roll = SurnameRoll(["Tailor", "Smith", "Taylor", "Tyler"])
    expected = ["Tailor", "Taylor", "Tyler"]
    assert roll.spot("Taylor wrote to Taylor.") == [("Taylor", expected), ("Taylor", expected)]


def test_lower_case_words_are_not_candidates():
    roll = SurnameRoll(["Smith"])
    assert roll.spot("ask smith or smyth") == []


def test_apostrophes_stay_inside_a_candidate():
    roll = SurnameRoll(["OBrian"])
    assert roll.spot("Ring O'Brien today") == [("O'Brien", ["OBrian"])]
