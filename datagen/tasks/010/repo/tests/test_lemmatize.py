import pytest

from inflecta.lemmas import UnknownLemma, Vocabulary, lemmatize

VOCAB = Vocabulary.from_text(
    """
    # nouns
    city
    woman
    box
    church
    knife
    meeting
    # verbs
    hope
    hop
    run
    meet
    walk
    # adjectives
    big
    nice
    happy
    """
)


def test_known_word_is_its_own_lemma_whatever_the_part_of_speech():
    assert lemmatize("  Meeting ", "verb", VOCAB) == "meeting"
    assert lemmatize("walk", "adverb", VOCAB) == "walk"


def test_rules_are_tried_in_priority_order():
    assert lemmatize("hoped", "verb", VOCAB) == "hope"
    assert lemmatize("hopped", "verb", VOCAB) == "hop"


def test_doubled_final_consonants_are_undone():
    assert lemmatize("running", "verb", VOCAB) == "run"
    assert lemmatize("biggest", "adj", VOCAB) == "big"


def test_noun_rules_cover_less_regular_plurals():
    assert lemmatize("Women", "noun", VOCAB) == "woman"
    assert lemmatize("knives", "noun", VOCAB) == "knife"
    assert lemmatize("churches", "noun", VOCAB) == "church"
    assert lemmatize("boxes", "noun", VOCAB) == "box"


def test_short_names_of_parts_of_speech_are_understood():
    assert lemmatize("Cities", "N", VOCAB) == "city"
    assert lemmatize("nicer", "a", VOCAB) == "nice"
    assert lemmatize("happier", "ADJ", VOCAB) == "happy"


def test_inflected_word_without_known_lemma_raises_unknown_lemma():
    with pytest.raises(UnknownLemma):
        lemmatize("blorked", "verb", VOCAB)
    with pytest.raises(UnknownLemma):
        lemmatize("glasses", "noun", VOCAB)


def test_unsupported_part_of_speech_and_empty_word_are_rejected():
    with pytest.raises(KeyError):
        lemmatize("quickly", "adverb", VOCAB)
    with pytest.raises(ValueError):
        lemmatize("   ", "noun", VOCAB)
