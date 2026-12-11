import pytest

from wordlathe.affixes import SuffixStat, suffix_profile

LEXICON = [
    ("kindness", 30),
    ("darkness", 20),
    ("sadness", 5),
    ("hopelessness", 3),
    ("hopeless", 12),
    ("useless", 8),
    ("careless", 4),
    ("helpful", 25),
    ("walking", 15),
    ("talking", 10),
    ("cats", 7),
    ("glass", 40),
    ("being", 50),
]


def test_profile_reports_types_and_frequency_per_million():
    assert suffix_profile(LEXICON) == [
        SuffixStat("ness", 4, 23.2),
        SuffixStat("ing", 2, 10.0),
        SuffixStat("less", 3, 9.6),
    ]


def test_words_without_a_valid_suffix_are_ignored():
    # "glass" ends in a double s and "being" would leave a two-letter stem.
    assert suffix_profile([("glass", 40), ("being", 50), ("moss", 9)], min_types=1) == []


def test_min_types_one_keeps_single_word_suffixes():
    assert suffix_profile(LEXICON, min_types=1) == [
        SuffixStat("ness", 4, 23.2),
        SuffixStat("ing", 2, 10.0),
        SuffixStat("ful", 1, 10.0),
        SuffixStat("less", 3, 9.6),
        SuffixStat("s", 1, 2.8),
    ]


def test_equal_frequencies_prefer_more_types_then_alphabetical_suffix():
    rows = [
        ("teacher", 12), ("farmer", 8),
        ("jumped", 15), ("walked", 5),
        ("quickly", 10), ("slowly", 6), ("bravely", 4),
    ]
    assert suffix_profile(rows) == [
        SuffixStat("ly", 3, 8.0),
        SuffixStat("ed", 2, 8.0),
        SuffixStat("er", 2, 8.0),
    ]


def test_repeated_words_are_matched_case_insensitively_and_counted_once():
    rows = [("Kindness", 10), ("kindness", 23), ("darkness", 0)]
    assert suffix_profile(rows) == [SuffixStat("ness", 2, 13.2)]


def test_min_types_below_one_is_rejected():
    with pytest.raises(ValueError):
        suffix_profile(LEXICON, min_types=0)
