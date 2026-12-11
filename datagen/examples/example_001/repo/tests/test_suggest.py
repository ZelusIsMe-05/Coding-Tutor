import pytest

from textkit.spelling import SpellCorrector


def make_corrector(max_distance=2.0):
    corrector = SpellCorrector(max_distance=max_distance)
    corrector.add_words(["car"] * 10 + ["cab"] * 5 + ["cat"] * 2 + ["email"] * 3)
    return corrector


def test_known_word_is_returned_alone_after_normalizing():
    corrector = make_corrector()
    assert corrector.suggest("E-Mail") == ["email"]


def test_neighboring_key_typo_ranks_above_more_frequent_words():
    corrector = make_corrector()
    assert corrector.suggest("cay") == ["cat", "car", "cab"]


def test_limit_truncates_ranked_suggestions():
    corrector = make_corrector()
    assert corrector.suggest("cay", limit=2) == ["cat", "car"]


def test_threshold_comes_from_the_corrector():
    strict = make_corrector(max_distance=0.5)
    assert strict.suggest("cay") == ["cat"]


def test_ties_are_broken_alphabetically():
    corrector = SpellCorrector()
    corrector.add_words(["mat", "bat", "hat"])
    assert corrector.suggest("zat") == ["bat", "hat", "mat"]


def test_no_close_word_returns_empty_list():
    corrector = make_corrector(max_distance=1.0)
    assert corrector.suggest("zebra") == []


def test_non_positive_limit_is_rejected():
    corrector = make_corrector()
    with pytest.raises(ValueError):
        corrector.suggest("cay", limit=0)
