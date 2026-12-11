import pytest

from rootline.stemming import repeated_stems


def test_inflected_forms_of_one_stem_are_reported():
    tokens = "She walked home and kept walking until the walks ended".split()
    assert repeated_stems(tokens) == [(5, "walk"), (8, "walk")]


def test_suffix_rules_map_derived_forms_to_one_stem():
    tokens = ["Happiness", "comes", "happily", ";", "stopped", "trains", "keep", "stopping"]
    assert repeated_stems(tokens) == [(2, "happy"), (7, "stop")]


def test_short_stems_are_ignored():
    tokens = "The cat sat. The cat ran off, the cat hid".split()
    assert repeated_stems(tokens) == []


def test_tokens_are_cleaned_like_the_rest_of_the_package():
    tokens = ["Café", "owners", "love", "their", "cafés", ";", "the", "owner's", "dog"]
    assert repeated_stems(tokens) == [(4, "cafe"), (7, "owner")]


def test_ignored_tokens_take_no_place_in_the_window():
    tokens = ["Painting", "is", "a", "joy", "for", "the", "2nd", "player2", "paints"]
    assert repeated_stems(tokens, window=1) == [(8, "paint")]


def test_repeats_outside_the_window_are_not_reported():
    tokens = ["walked", "home", "slowly", "walking"]
    assert repeated_stems(tokens, window=2) == []
    assert repeated_stems(tokens, window=3) == [(3, "walk")]


def test_window_below_one_is_rejected():
    with pytest.raises(ValueError):
        repeated_stems(["walked", "walking"], window=0)
