import pytest

from namesake.variants import variant_groups


def test_spellings_that_sound_alike_form_one_group():
    names = ["Christoph", "Baker", "Kristof", "Kristoff"]
    assert variant_groups(names) == [["Kristof", "Kristoff", "Christoph"]]


def test_silent_initial_letters_follow_the_surname_rules():
    names = ["Knight", "Wright", "Night", "Right", "Nite"]
    assert variant_groups(names) == [["Night", "Knight"], ["Right", "Wright"]]


def test_plain_spelling_is_preferred_over_accented_one():
    names = ["Müller", "Mueller", "Muller", "Miller"]
    assert variant_groups(names) == [["Miller", "Muller", "Mueller", "Müller"]]


def test_punctuation_counts_against_a_spelling():
    names = ["O'Neill", "ONeil", "Oneal"]
    assert variant_groups(names) == [["Oneal", "ONeil", "O'Neill"]]


def test_repeats_blanks_and_singletons_are_dropped():
    names = ["  Smith ", "Smith", "", "???", "Jones", "Smyth"]
    assert variant_groups(names) == [["Smith", "Smyth"]]


def test_min_size_one_keeps_every_sound_in_first_seen_order():
    names = ["Jones", "Smyth", "Baker", "Smith", "Jonas"]
    assert variant_groups(names, min_size=1) == [["Jonas", "Jones"], ["Smith", "Smyth"], ["Baker"]]


def test_min_size_below_one_is_rejected():
    with pytest.raises(ValueError):
        variant_groups(["Smith"], min_size=0)
