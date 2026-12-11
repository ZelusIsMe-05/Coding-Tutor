import pytest

from lemmabox.lemmatizer import Lemmatizer


def test_known_form_is_its_own_lemma():
    lem = Lemmatizer()
    assert lem.find_lemma("Walk", "verb") == "walk"


def test_rules_chain_through_consonant_undoubling():
    lem = Lemmatizer()
    assert lem.find_lemma("stopped", "verb") == "stop"
    assert lem.find_lemma("running", "verb") == "run"


def test_cheapest_rewrite_accepted_by_the_lexicon_wins():
    lem = Lemmatizer()
    assert lem.find_lemma("hoping", "verb") == "hope"
    assert lem.find_lemma("larger", "adj") == "large"


def test_irregular_forms_bypass_the_rules():
    lem = Lemmatizer()
    assert lem.find_lemma("Mice", "noun") == "mouse"
    assert lem.find_lemma("went", "verb") == "go"


def test_compound_is_accepted_through_its_head():
    lem = Lemmatizer()
    assert lem.find_lemma("sheep-dogs", "noun") == "sheep-dog"


def test_equally_cheap_lemmas_resolve_alphabetically():
    lem = Lemmatizer()
    assert lem.find_lemma("axes", "noun") == "ax"


def test_found_lemmas_are_tallied_but_failures_are_not():
    lem = Lemmatizer()
    for word in ["stopped", "stops", "running"]:
        lem.find_lemma(word, "verb")
    lem.find_lemma("mice", "noun")
    assert lem.find_lemma("xyzzy", "noun") is None
    assert lem.frequent_lemmas(3) == [("stop", 2), ("mouse", 1), ("run", 1)]
    assert len(lem) == 3


def test_part_of_speech_without_rules_is_rejected():
    lem = Lemmatizer()
    with pytest.raises(ValueError):
        lem.find_lemma("quickly", "adverb")
    assert lem.frequent_lemmas() == []
