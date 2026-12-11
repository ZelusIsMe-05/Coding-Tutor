import pytest

from partwise.splitter import CompoundSplitter

LEXICON = [
    "Haus", "Tür", "Arbeit", "Zimmer", "Kind", "Hund", "Hütte", "Straße", "Bahn",
    "Spiel", "Spiele", "Abend", "Wasser", "Melone", "Wassermelone", "Ei", "Weiß",
]


@pytest.fixture
def splitter():
    return CompoundSplitter(LEXICON)


def test_compound_of_two_known_words_is_split_in_lexicon_spelling(splitter):
    assert splitter.split("Haustür") == ["haus", "tuer"]


def test_linking_elements_between_parts_are_dropped(splitter):
    assert splitter.split("Arbeitszimmer") == ["arbeit", "zimmer"]
    assert splitter.split("Kinderzimmer") == ["kind", "zimmer"]
    assert splitter.split("Hundehütte") == ["hund", "huette"]


def test_sharp_s_and_hyphen_are_normalized_before_lookup(splitter):
    assert splitter.split("Straßen-Bahn") == ["strasse", "bahn"]


def test_shortest_first_part_wins(splitter):
    assert splitter.split("Spieleabend") == ["spiel", "abend"]


def test_word_in_the_lexicon_is_not_split(splitter):
    assert splitter.split("Wassermelone") == ["wassermelone"]
    assert splitter.split("ZIMMER") == ["zimmer"]


def test_word_that_cannot_be_split_comes_back_normalized(splitter):
    # "Ei" is too short to be kept in the lexicon, so "Eiweiß" has no known first part
    assert splitter.split("Eiweiß") == ["eiweiss"]
