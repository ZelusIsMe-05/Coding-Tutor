import pytest

from stemcraft.lemmatizer import Lemmatizer


def test_cheaper_rule_beats_more_frequent_lemma():
    lemmatizer = Lemmatizer.from_counts({"ride": 50, "rid": 5})
    assert lemmatizer.best_lemmas("rides") == [("rid", "NNS"), ("ride", "NNS"), ("ride", "VBZ")]


def test_k_limits_the_number_of_analyses():
    lemmatizer = Lemmatizer.from_counts({"ride": 50, "rid": 5})
    assert lemmatizer.best_lemmas("Rides", k=2) == [("rid", "NNS"), ("ride", "NNS")]


def test_frequency_breaks_ties_between_equal_costs():
    lemmatizer = Lemmatizer.from_counts({"but": 10, "butt": 30, "butte": 1})
    assert lemmatizer.best_lemmas("Butted") == [("butte", "VBD"), ("butt", "VBD"), ("but", "VBD")]


def test_doubled_consonant_is_undone():
    lemmatizer = Lemmatizer.from_counts({"hop": 7, "hope": 20})
    assert lemmatizer.best_lemmas("Hopping") == [("hop", "VBG")]
    assert lemmatizer.best_lemmas("hoping") == [("hope", "VBG"), ("hop", "VBG")]


def test_only_some_consonants_are_undoubled():
    lemmatizer = Lemmatizer.from_counts({"pass": 40, "pas": 2})
    assert lemmatizer.best_lemmas("passes") == [("pass", "NNS")]


def test_y_is_restored_by_the_cheapest_rules():
    lemmatizer = Lemmatizer.from_counts({"city": 25, "happy": 9, "carry": 4})
    assert lemmatizer.best_lemmas("Cities") == [("city", "NNS")]
    assert lemmatizer.best_lemmas("happier") == [("happy", "JJR")]
    assert lemmatizer.best_lemmas("CARRIED") == [("carry", "VBD")]


def test_unknown_or_too_short_words_have_no_analysis():
    lemmatizer = Lemmatizer.from_counts({"i": 100, "ride": 3})
    assert lemmatizer.best_lemmas("Xyzzy") == []
    assert lemmatizer.best_lemmas("Is") == []


def test_k_below_one_is_rejected():
    lemmatizer = Lemmatizer.from_counts({"ride": 3})
    with pytest.raises(ValueError):
        lemmatizer.best_lemmas("rides", k=0)
