import pytest

from typoscope.confusion import ConfusionModel


def test_observed_substitution_lowers_an_already_computed_distance():
    model = ConfusionModel()
    assert model.distance("thw", "the") == 1.0
    assert model.observe("thw", "the") == 1
    assert model.distance("thw", "the") == 0.5


def test_learned_costs_change_the_closest_candidate():
    model = ConfusionModel()
    assert model.closest("thw", ["thy", "tho"]) == "tho"
    model.observe("thw", "thy")
    assert model.closest("thw", ["thy", "tho"]) == "thy"


def test_swapped_letters_are_recorded_as_two_substitutions():
    model = ConfusionModel()
    assert model.observe("recieve", "receive") == 2
    assert model.confusion_count("i", "e") == 1
    assert model.confusion_count("e", "i") == 1


def test_missing_letter_is_learned_as_an_insertion():
    model = ConfusionModel()
    assert model.observe("helo", "hello") == 1
    assert model.confusion_count("", "l") == 1
    assert model.distance("helo", "hello") == 0.5
    assert model.distance("hel", "hell") == 0.5


def test_repeated_observations_accumulate_down_to_the_floor():
    model = ConfusionModel()
    model.observe("thw", "the")
    model.observe("thw", "the")
    assert model.distance("thw", "the") == pytest.approx(1 / 3)
    model.observe("thw", "the")
    model.observe("thw", "the")
    assert model.distance("thw", "the") == 0.25


def test_identical_strings_teach_nothing():
    model = ConfusionModel()
    assert model.observe("cat", "cat") == 0
    assert model.top_confusions() == []


def test_corrections_beyond_max_edits_are_ignored():
    model = ConfusionModel()
    assert model.distance("cat", "dog") == 3.0
    assert model.observe("cat", "dog") == 0
    assert model.top_confusions() == []
    assert model.distance("cat", "dog") == 3.0
    assert model.observe("cat", "dog", max_edits=3) == 3
    assert model.distance("cat", "dog") == 1.5
