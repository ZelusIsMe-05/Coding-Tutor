import pytest

from lattice.emissions import estimate_emissions

SENTENCES = [
    [("The", "DET"), ("dog", "NOUN"), ("barked", "VERB")],
    [("the", "DET"), ("Dog", "NOUN"), ("slept", "VERB"), ("in", "ADP"), ("1999", "NUM")],
    [("NASA", "PROPN"), ("launched", "VERB"), ("42", "NUM"), ("well-known", "ADJ"), ("probes", "NOUN")],
    [("NASA", "PROPN"), ("is", "AUX"), ("known", "ADJ")],
]


def test_probabilities_are_relative_to_each_tag():
    table = estimate_emissions(SENTENCES)
    assert table["NOUN"] == {"dog": pytest.approx(2 / 3), "_RARE_": pytest.approx(1 / 3)}
    assert table["DET"] == {"the": pytest.approx(1.0)}


def test_rare_forms_share_the_placeholder():
    table = estimate_emissions(SENTENCES)
    assert table["VERB"] == {"_RARE_": pytest.approx(1.0)}
    assert table["AUX"] == {"_RARE_": pytest.approx(1.0)}


def test_acronyms_keep_their_case():
    table = estimate_emissions(SENTENCES)
    assert table["PROPN"] == {"NASA": pytest.approx(1.0)}


def test_numbers_fold_to_one_form():
    table = estimate_emissions(SENTENCES)
    assert table["NUM"] == {"_NUM_": pytest.approx(1.0)}


def test_hyphenated_words_count_as_their_last_part():
    table = estimate_emissions(SENTENCES)
    assert table["ADJ"] == {"known": pytest.approx(1.0)}


def test_min_count_one_keeps_every_folded_form():
    table = estimate_emissions(iter(SENTENCES), min_count=1)
    assert list(table) == ["ADJ", "ADP", "AUX", "DET", "NOUN", "NUM", "PROPN", "VERB"]
    assert table["VERB"] == {
        "barked": pytest.approx(1 / 3),
        "slept": pytest.approx(1 / 3),
        "launched": pytest.approx(1 / 3),
    }
    assert table["NOUN"] == {"dog": pytest.approx(2 / 3), "probes": pytest.approx(1 / 3)}


def test_empty_corpus_and_invalid_min_count():
    assert estimate_emissions([]) == {}
    with pytest.raises(ValueError):
        estimate_emissions(SENTENCES, min_count=0)
