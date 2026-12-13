import math

import pytest

from tracery.decode import best_tag_sequence

TAGS = ["DET", "NOUN", "VERB"]

TRANSITIONS = {
    "#": {"DET": 100, "NOUN": 200, "VERB": 400},
    "DET": {"NOUN": 50, "VERB": 500},
    "NOUN": {"NOUN": 300, "VERB": 100, "#": 100},
    "VERB": {"DET": 100, "NOUN": 200, "#": 400},
}

EMISSIONS = {
    "DET": {"the": 50, "a": 100},
    "NOUN": {"dog": 300, "dogs": 400, "bark": 600, "park": 500},
    "VERB": {"bark": 200, "barks": 250, "runs": 300, "park": 500},
}

LN2 = math.log(2)


def test_decodes_the_cheapest_path_with_its_log_probability():
    tags, logprob = best_tag_sequence(["The", "dog", "barks"], TAGS, TRANSITIONS, EMISSIONS)
    assert tags == ["DET", "NOUN", "VERB"]
    # total cost 1250 = 12.5 bits
    assert logprob == pytest.approx(-12.5 * LN2)


def test_unseen_word_pays_a_penalty_instead_of_blocking():
    tags, logprob = best_tag_sequence(["the", "cat", "runs"], TAGS, TRANSITIONS, EMISSIONS)
    assert tags == ["DET", "NOUN", "VERB"]
    assert logprob == pytest.approx(-20.0 * LN2)


def test_hyphenated_word_backs_off_to_its_last_part():
    tags, logprob = best_tag_sequence(["The", "guide-dog", "barks"], TAGS, TRANSITIONS, EMISSIONS)
    assert tags == ["DET", "NOUN", "VERB"]
    assert logprob == pytest.approx(-12.5 * LN2)


def test_path_pays_the_final_boundary_transition():
    # Before the end transition VERB is cheaper for "park" (1100 vs 1300),
    # but ending on a verb costs 400 against 100 for a noun.
    tags, logprob = best_tag_sequence(["the", "dog", "park"], TAGS, TRANSITIONS, EMISSIONS)
    assert tags == ["DET", "NOUN", "NOUN"]
    assert logprob == pytest.approx(-14.0 * LN2)


def test_function_words_keep_their_closed_class_tag():
    # A music-domain model where "the" is also seen as a noun (the band "The The").
    transitions = {
        "#": {"DET": 300, "NOUN": 100},
        "DET": {"NOUN": 100},
        "NOUN": {"DET": 300, "NOUN": 100, "#": 100},
    }
    emissions = {"DET": {"the": 100}, "NOUN": {"the": 200, "band": 100}}
    tags, logprob = best_tag_sequence(["The", "band"], ["DET", "NOUN"], transitions, emissions)
    assert tags == ["DET", "NOUN"]
    assert logprob == pytest.approx(-7.0 * LN2)


def test_ties_keep_the_tag_listed_first():
    transitions = {"#": {"ADJ": 100, "NOUN": 100}, "ADJ": {"#": 100}, "NOUN": {"#": 100}}
    emissions = {"ADJ": {"light": 200}, "NOUN": {"light": 200}}
    assert best_tag_sequence(["Light"], ["ADJ", "NOUN"], transitions, emissions) == (["ADJ"], pytest.approx(-4.0 * LN2))
    assert best_tag_sequence(["Light"], ["NOUN", "ADJ"], transitions, emissions) == (["NOUN"], pytest.approx(-4.0 * LN2))


def test_no_possible_path_raises():
    # DET can never end a sentence, and "the" can only be a DET.
    with pytest.raises(ValueError):
        best_tag_sequence(["dog"], ["DET"], TRANSITIONS, EMISSIONS)
    with pytest.raises(ValueError):
        best_tag_sequence(["The"], TAGS, TRANSITIONS, EMISSIONS)


def test_empty_sentence_has_empty_path():
    assert best_tag_sequence([], TAGS, TRANSITIONS, EMISSIONS) == ([], 0.0)
