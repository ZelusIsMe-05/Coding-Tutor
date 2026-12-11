import pytest

from compositor.hyphenation import Hyphenator


def test_word_that_fits_is_returned_whole():
    assert Hyphenator().split_to_fit("teacher", 7) == ("teacher", "")


def test_last_break_that_fits_with_its_hyphen_is_chosen():
    hyphenator = Hyphenator()
    assert hyphenator.split_to_fit("hyphenation", 7) == ("hyphe-", "nation")
    assert hyphenator.split_to_fit("hyphenation", 8) == ("hyphena-", "tion")
    assert hyphenator.split_to_fit("hyphenation", 3) == ("hy-", "phenation")


def test_onset_clusters_move_to_the_next_fragment():
    hyphenator = Hyphenator()
    assert hyphenator.split_to_fit("Teacher", 5) == ("Tea-", "cher")
    assert hyphenator.split_to_fit("complete", 6) == ("com-", "plete")


def test_fragments_respect_the_minimum_sizes_of_the_hyphenator():
    strict = Hyphenator()
    assert strict.split_to_fit("about", 4) == ("", "about")
    assert strict.split_to_fit("happy", 4) == ("", "happy")
    loose = Hyphenator(min_left=1, min_right=2)
    assert loose.split_to_fit("about", 4) == ("a-", "bout")
    assert loose.split_to_fit("happy", 4) == ("hap-", "py")


def test_word_is_cleaned_before_it_is_measured_and_split():
    hyphenator = Hyphenator()
    assert hyphenator.split_to_fit("hy­phen­ation", 7) == ("hyphe-", "nation")
    assert hyphenator.split_to_fit("eﬃcient", 6) == ("effi-", "cient")
    assert hyphenator.split_to_fit("​won’t ", 5) == ("won't", "")


def test_word_without_a_fitting_break_moves_to_the_next_line():
    hyphenator = Hyphenator()
    assert hyphenator.split_to_fit("hyphenation", 2) == ("", "hyphenation")
    assert hyphenator.split_to_fit("strength", 5) == ("", "strength")


def test_negative_room_is_rejected():
    with pytest.raises(ValueError):
        Hyphenator().split_to_fit("word", -1)
