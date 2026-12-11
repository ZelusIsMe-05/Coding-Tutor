import pytest

from cleaver.errors import CleaverError, TokenLimitError
from cleaver.words import cleave


def test_plain_words_get_lowercased_norms():
    assert cleave("The Cat sat") == [("The", "the"), ("Cat", "cat"), ("sat", "sat")]


def test_contractions_split_into_registered_pieces():
    assert cleave("Don't panic, we can't.") == [
        ("Do", "do"), ("n't", "not"), ("panic", "panic"), (",", ","),
        ("we", "we"), ("ca", "can"), ("n't", "not"), (".", "."),
    ]


def test_special_pieces_keep_the_original_casing():
    assert cleave("I'm GONNA go") == [
        ("I", "i"), ("'m", "am"), ("GON", "going"), ("NA", "to"), ("go", "go"),
    ]


def test_urls_stay_whole_and_keep_their_case():
    assert cleave("Docs: www.Example.org/Guide. (ftp://Files.net/a)") == [
        ("Docs", "docs"), (":", ":"),
        ("www.Example.org/Guide", "www.Example.org/Guide"), (".", "."),
        ("(", "("), ("ftp://Files.net/a", "ftp://Files.net/a"), (")", ")"),
    ]


def test_ellipsis_stays_one_token_and_quotes_are_peeled():
    assert cleave('"Wait..." (she said)') == [
        ('"', '"'), ("Wait", "wait"), ("...", "..."), ('"', '"'),
        ("(", "("), ("she", "she"), ("said", "said"), (")", ")"),
    ]


def test_token_limit_raises_project_error_with_offset():
    with pytest.raises(TokenLimitError) as info:
        cleave("one two three four", max_tokens=3)
    assert isinstance(info.value, CleaverError)
    assert info.value.limit == 3
    assert info.value.offset == 14


def test_limit_counts_every_piece_of_a_chunk():
    assert cleave("we can't", max_tokens=3) == [("we", "we"), ("ca", "can"), ("n't", "not")]
    with pytest.raises(TokenLimitError) as info:
        cleave("we can't", max_tokens=2)
    assert info.value.offset == 3


def test_blank_text_gives_no_pairs():
    assert cleave("  \n\t ") == []
