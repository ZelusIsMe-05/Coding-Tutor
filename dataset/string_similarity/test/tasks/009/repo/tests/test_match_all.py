import pytest

from nearmiss.lexicon import FuzzyLexicon
from nearmiss.validation import TermError

NAMES = [
    "John", "Jon", "Joan", "Jane",
    "Cate", "Kathy",
    "O'Brien", "O'Brian",
    "Smith", "Smyth", "Schmidt",
    "Zoë",
]


def make_lexicon(**options):
    return FuzzyLexicon.from_names(NAMES, **options)


def test_swapped_letters_match_within_the_phonetic_block():
    lexicon = make_lexicon()
    assert lexicon.match_all(["Jhon"]) == {"jhon": {"john", "jon"}}


def test_close_spellings_under_another_key_are_not_compared():
    lexicon = make_lexicon()
    assert lexicon.match_all(["Kate", "Cathy"]) == {"kate": set(), "cathy": set()}


def test_queries_are_normalized_like_stored_names():
    lexicon = make_lexicon()
    result = lexicon.match_all(["  O'BRIEN ", "o-brien", "ZOË"])
    assert result == {"obrien": {"obrien", "obrian"}, "zoe": {"zoe"}}


def test_invalid_query_raises_the_validation_error_and_records_nothing():
    lexicon = make_lexicon()
    with pytest.raises(TermError) as excinfo:
        lexicon.match_all(["Jhon", "J0hn"])
    assert excinfo.value.code == "bad-char"
    with pytest.raises(TermError) as excinfo:
        lexicon.match_all(["Jon", "  -  "])
    assert excinfo.value.code == "empty"
    assert lexicon.top_hits() == []


def test_each_distinct_query_adds_one_hit_per_matched_name():
    lexicon = make_lexicon()
    result = lexicon.match_all(["Jhon", "JHON", "jon"])
    assert result == {"jhon": {"john", "jon"}, "jon": {"john", "jon", "joan"}}
    assert lexicon.top_hits(3) == [("john", 2), ("jon", 2), ("joan", 1)]


def test_tolerance_and_swap_cost_come_from_the_lexicon():
    strict = make_lexicon(tolerance=0.5)
    assert strict.match_all(["Jhon"]) == {"jhon": {"john"}}
    costly_swaps = make_lexicon(swap_cost=1.5)
    assert costly_swaps.match_all(["Jhon"]) == {"jhon": {"jon"}}


def test_empty_input_and_unknown_keys_match_nothing():
    lexicon = make_lexicon()
    assert lexicon.match_all([]) == {}
    assert lexicon.match_all(["Xavier"]) == {"xavier": set()}
    assert lexicon.top_hits() == []
