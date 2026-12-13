import pytest

from orrery.clusters import bisect_words

WATER = {
    "lake": {"swim": 10.0, "boat": 1.0},
    "pond": {"swim": 1.0, "boat": 10.0},
    "ferry": {"boat": 5.0, "ticket": 5.0},
}

WEATHER = {
    "freezing": {"ice": 1.0, "snow": 1.0, "frost": 1.0},
    "cool": {"frost": 1.0, "breeze": 1.0, "spring": 1.0},
    "mild": {"breeze": 2.0, "spring": 2.0, "sunny": 2.0},
    "warm": {"spring": 1.0, "sunny": 1.0, "summer": 1.0},
    "hot": {"sunny": 1.0, "summer": 1.0, "desert": 2.0},
}


def test_words_join_the_pole_sharing_more_context_weight():
    # lake (weight 11, alphabetically before pond) seeds the first half and ferry (6/21) the second.
    # pond shares both of lake's contexts (22/22) but only "boat" with ferry (15/21).
    assert bisect_words(WATER, max_leaf=2) == (("lake", "pond"), ("ferry",))


def test_groups_are_split_around_their_heaviest_word():
    # mild (weight 6) seeds every split; freezing (0) and then hot (3/10) are least similar to it.
    # warm stays with mild (6/9) rather than hot (4/7).
    assert bisect_words(WEATHER, max_leaf=3) == ((("cool", "mild", "warm"), ("hot",)), ("freezing",))


def test_splitting_continues_down_to_max_leaf():
    assert bisect_words(WATER, max_leaf=1) == ((("lake",), ("pond",)), ("ferry",))


def test_small_vocabulary_is_one_sorted_leaf():
    assert bisect_words(WEATHER, max_leaf=5) == ("cool", "freezing", "hot", "mild", "warm")


def test_empty_vocabulary_gives_an_empty_tuple():
    assert bisect_words({}) == ()


def test_max_leaf_below_one_is_rejected():
    with pytest.raises(ValueError):
        bisect_words(WATER, max_leaf=0)
