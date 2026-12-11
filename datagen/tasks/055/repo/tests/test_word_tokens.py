import pytest

from chisel.errors import TokenLimitExceeded
from chisel.words import word_tokens


def test_contractions_are_split_into_stem_and_clitic():
    assert word_tokens("I can't stay, we're late.") == [
        "I", "ca", "n't", "stay", ",", "we", "'re", "late", ".",
    ]


def test_zero_width_characters_and_curly_apostrophes_are_cleaned():
    text = "The data​base won’t load"
    assert word_tokens(text) == ["The", "database", "wo", "n't", "load"]


def test_compatibility_forms_and_soft_hyphens_are_normalized():
    # full-width C, a soft hyphen inside the word and the "fi" ligature
    assert word_tokens("Ｃo­operation ﬁnally") == ["Cooperation", "finally"]


def test_url_keeps_its_text_but_not_trailing_punctuation():
    assert word_tokens("Docs: https://chisel.dev/Guide?page=2.") == [
        "Docs", ":", "https://chisel.dev/Guide?page=2", ".",
    ]


def test_www_address_inside_brackets_is_one_token():
    assert word_tokens("(see www.example.org/faq)!") == [
        "(", "see", "www.example.org/faq", ")", "!",
    ]


def test_limit_counts_clitics_and_raises_the_project_error():
    assert word_tokens("Don't stop", limit=3) == ["Do", "n't", "stop"]
    with pytest.raises(TokenLimitExceeded):
        word_tokens("Don't stop", limit=2)


def test_blank_or_invisible_text_gives_no_tokens():
    assert word_tokens("") == []
    assert word_tokens("​ ﻿\t\n") == []


def test_limit_below_one_is_rejected():
    with pytest.raises(ValueError):
        word_tokens("anything", limit=0)
