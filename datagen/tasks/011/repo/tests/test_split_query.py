import pytest

from quarry.errors import QuerySyntaxError
from quarry.query import split_query


def test_words_and_phrases_become_tokens_in_order():
    assert split_query('solar  "wind   power" grid') == ["solar", '"wind power"', "grid"]


def test_leading_signs_are_split_from_words_and_phrases():
    assert split_query('+solar -"coal plant" fuel') == ["+", "solar", "-", '"coal plant"', "fuel"]


def test_detached_signs_are_dropped_and_inner_hyphens_kept():
    assert split_query("e-mail - spam +") == ["e-mail", "spam"]


def test_a_quote_ends_the_word_before_it():
    assert split_query('cheap"flights" now') == ["cheap", '"flights"', "now"]


def test_blank_phrases_and_blank_text_give_no_tokens():
    assert split_query('""  "  \t " tea') == ["tea"]
    assert split_query("  \t ") == []
    assert split_query("") == []


def test_unterminated_phrase_raises_syntax_error_at_the_opening_quote():
    with pytest.raises(QuerySyntaxError) as excinfo:
        split_query('red "blue green')
    assert excinfo.value.offset == 4
    with pytest.raises(QuerySyntaxError) as excinfo:
        split_query('"a" -"b" "c')
    assert excinfo.value.offset == 9
