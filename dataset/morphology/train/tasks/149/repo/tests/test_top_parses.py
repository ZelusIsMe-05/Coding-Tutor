import pytest

from stemlet.suffixes import SuffixRule, SuffixStemmer

RULES = [
    SuffixRule("s", "", "N.PL"),
    SuffixRule("es", "", "N.PL"),
    SuffixRule("ies", "y", "N.PL"),
    SuffixRule("s", "", "V.3SG", cost=2),
    SuffixRule("ing", "", "V.PROG"),
    SuffixRule("ing", "e", "V.PROG", cost=2),
    SuffixRule("ers", "", "N.AGT.PL", cost=2),
]


def make_stemmer(min_stem=2):
    stemmer = SuffixStemmer(RULES, min_stem=min_stem)
    stemmer.add_irregular("geese", "goose", "N.PL")
    return stemmer


def test_irregular_form_is_the_only_analysis():
    assert make_stemmer().top_parses("  Geese") == [("goose", "N.PL")]


def test_equal_cost_prefers_the_longer_suffix():
    assert make_stemmer().top_parses("Berries ") == [
        ("berry", "N.PL"),
        ("berri", "N.PL"),
        ("berrie", "N.PL"),
    ]


def test_cheaper_rule_outranks_a_longer_suffix():
    assert make_stemmer().top_parses("walkers") == [
        ("walker", "N.PL"),
        ("walk", "N.AGT.PL"),
        ("walker", "V.3SG"),
    ]


def test_equal_rank_falls_back_to_alphabetical_stem():
    stemmer = SuffixStemmer([SuffixRule("ing", "e", "V.PROG"), SuffixRule("ing", "", "V.PROG")])
    assert stemmer.top_parses("hoping") == [("hop", "V.PROG"), ("hope", "V.PROG")]


def test_stem_without_a_vowel_is_rejected():
    assert make_stemmer().top_parses("string") == [("stre", "V.PROG")]


def test_minimum_stem_length_comes_from_the_stemmer():
    assert make_stemmer().top_parses("is") == []
    assert make_stemmer().top_parses("hopes") == [
        ("hop", "N.PL"),
        ("hope", "N.PL"),
        ("hope", "V.3SG"),
    ]
    assert make_stemmer(min_stem=4).top_parses("hopes") == [("hope", "N.PL"), ("hope", "V.3SG")]


def test_k_limits_the_analyses_and_must_be_positive():
    stemmer = make_stemmer()
    assert stemmer.top_parses("walkers", k=1) == [("walker", "N.PL")]
    with pytest.raises(ValueError):
        stemmer.top_parses("walkers", k=0)
