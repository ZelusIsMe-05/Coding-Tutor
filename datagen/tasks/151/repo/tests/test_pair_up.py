import pytest

from joinery.linkage import pair_up


def test_links_records_with_trigram_scores():
    left = ["Acme Corp", "Tyrell", "Cyberdyne"]
    right = ["Cyberdine", "Tyrel", "ACME  corp"]
    # acme corp: identical once folded; tyrell/tyrel: 10/13; cyberdyne/cyberdine: 14/20
    assert pair_up(left, right) == [(0, 2, 1.0), (1, 1, 0.769), (2, 0, 0.7)]


def test_default_threshold_separates_close_scores():
    left = ["Wayne Ent", "Kim Park"]
    right = ["Kimberly Park", "Wayne Enterprises"]
    # wayne ent/wayne enterprises: 18/28 kept; kim park/kimberly park: 14/23 dropped
    assert pair_up(left, right) == [(0, 1, 0.643)]


def test_highest_score_is_linked_first():
    left = ["Jon Smith", "John Smith"]
    right = ["John Smith", "Jonathan Smith"]
    # john smith/john smith (1.0) takes the right record that jon smith prefers (16/21),
    # so jon smith falls back to jonathan smith (18/25)
    assert pair_up(left, right) == [(0, 1, 0.72), (1, 0, 1.0)]


def test_ties_go_to_smaller_indices():
    assert pair_up(["Ann Lee", "ann  lee"], ["ANN LEE"]) == [(0, 0, 1.0)]
    assert pair_up(["Ann Lee"], ["ann lee", "Ann Lee"]) == [(0, 0, 1.0)]


def test_explicit_min_score_overrides_the_default():
    assert pair_up(["Kim Park"], ["Kimberly Park"]) == []
    assert pair_up(["Kim Park"], ["Kimberly Park"], min_score=0.6) == [(0, 0, 0.609)]
    assert pair_up(["Wayne Ent"], ["Wayne Enterprises"], min_score=0.65) == []


def test_invalid_min_score_is_rejected():
    with pytest.raises(ValueError):
        pair_up(["a"], ["a"], min_score=0)
    with pytest.raises(ValueError):
        pair_up(["a"], ["a"], min_score=1.5)


def test_empty_side_gives_no_links():
    assert pair_up([], ["Acme Corp"]) == []
    assert pair_up(["Acme Corp"], []) == []
