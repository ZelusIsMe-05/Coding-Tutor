import pytest

from morphemia.lemmatizer import SuffixLemmatizer

# "-ed" is seen more often, but "-d" is learned from more distinct lemmas.
PAST_SAMPLE = [
    ("walked", "walk", "PAST"),
    ("walked", "walk", "PAST"),
    ("walked", "walk", "PAST"),
    ("talked", "talk", "PAST"),
    ("hoped", "hope", "PAST"),
    ("baked", "bake", "PAST"),
    ("smiled", "smile", "PAST"),
]


def test_rules_are_ranked_by_distinct_supporting_lemmas_not_by_frequency():
    rules = SuffixLemmatizer().induce_rules(PAST_SAMPLE)
    assert rules == {"PAST": [("d", ""), ("ed", "")]}


def test_equal_support_prefers_the_longer_stripped_ending():
    examples = [
        ("hoped", "hope", "PAST"),
        ("baked", "bake", "PAST"),
        ("walked", "walk", "PAST"),
        ("jumped", "jump", "PAST"),
        ("cats", "cat", "PL"),
        ("boxes", "box", "PL"),
    ]
    rules = SuffixLemmatizer().induce_rules(examples)
    assert rules == {
        "PAST": [("ed", ""), ("d", "")],
        "PL": [("es", ""), ("s", "")],
    }


def test_replacement_strings_come_from_the_part_after_the_common_prefix():
    examples = [
        ("tried", "try", "PAST"),
        ("ran", "run", "PAST"),
        ("cried", "cry", "PAST"),
        ("men", "man", "PL"),
        ("oxen", "ox", "PL"),
    ]
    rules = SuffixLemmatizer().induce_rules(examples)
    assert rules == {
        "PAST": [("ied", "y"), ("an", "un")],
        "PL": [("en", ""), ("en", "an")],
    }


def test_min_support_drops_weak_rules_and_empty_tags():
    examples = [
        ("hoped", "hope", "PAST"),
        ("baked", "bake", "PAST"),
        ("walked", "walk", "PAST"),
        ("walked", "walk", "PAST"),
        ("mice", "mouse", "PL"),
        ("geese", "goose", "PL"),
    ]
    rules = SuffixLemmatizer().induce_rules(examples, min_support=2)
    assert rules == {"PAST": [("d", "")]}


def test_identity_pairs_are_ignored_and_case_does_not_matter():
    examples = [
        ("Sheep", "sheep", "PL"),
        ("deer", "DEER", "PL"),
        ("Walked", "walk", "PAST"),
        ("walked", "Walk", "PAST"),
    ]
    lemmatizer = SuffixLemmatizer()
    assert lemmatizer.induce_rules(examples) == {"PAST": [("ed", "")]}
    assert lemmatizer.induce_rules(examples, min_support=2) == {}


def test_fitted_lemmatizer_tries_the_best_supported_rule_first():
    lemmatizer = SuffixLemmatizer().fit(PAST_SAMPLE)
    assert lemmatizer.lemmatize("Hoped", "PAST") == "hope"
    assert lemmatizer.lemmatize("smiled", "PAST") == "smile"


def test_min_support_below_one_is_rejected():
    with pytest.raises(ValueError):
        SuffixLemmatizer().induce_rules(PAST_SAMPLE, min_support=0)
