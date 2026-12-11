import pytest

from markable.agreement import category_agreement


def test_different_labels_of_one_category_agree():
    first = [("d1", 0, 5, "person"), ("d1", 10, 16, "city")]
    second = [("d1", 0, 5, "organization"), ("d1", 10, 16, "country")]
    assert category_agreement(first, second) == {"agent": 1.0, "place": 1.0}


def test_partial_agreement_is_dice_per_category():
    first = [("d1", 0, 4, "person"), ("d1", 20, 25, "person"), ("d2", 3, 9, "date")]
    second = iter([("d1", 0, 4, "person"), ("d2", 3, 9, "duration"), ("d2", 30, 38, "duration")])
    scores = category_agreement(first, second)
    assert scores == {"agent": pytest.approx(2 / 3), "time": pytest.approx(2 / 3)}


def test_category_marked_by_one_annotator_scores_zero():
    first = [("d1", 0, 5, "facility")]
    second = [("d1", 0, 5, "person")]
    assert category_agreement(first, second) == {"agent": 0.0, "place": 0.0}


def test_duplicates_collapsing_to_one_category_count_once():
    first = [("d3", 4, 9, "city"), ("d3", 4, 9, "country")]
    second = [("d3", 4, 9, "facility")]
    assert category_agreement(first, second) == {"place": 1.0}


def test_labels_outside_the_tag_set_are_rejected():
    first = [("d1", 0, 3, "weapon")]
    second = [("d1", 0, 3, "vehicle"), ("d1", 5, 9, "city")]
    with pytest.raises(ValueError, match="vehicle, weapon"):
        category_agreement(first, second)


def test_empty_inputs_give_empty_result():
    assert category_agreement([], []) == {}
