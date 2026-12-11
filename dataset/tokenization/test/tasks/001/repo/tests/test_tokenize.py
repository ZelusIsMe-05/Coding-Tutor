from lexmill.tokenizer import Tokenizer
from lexmill.tokens import Token

GRIN = "\U0001F600"
PARTY = "\U0001F389"


def test_words_symbols_and_numbers_get_spans_and_kinds():
    tokens = Tokenizer().tokenize("Hi, Bob! It costs 1,000.50 now")
    assert tokens == [
        Token("Hi", 0, 2, "word"),
        Token(",", 2, 3, "symbol"),
        Token("Bob", 4, 7, "word"),
        Token("!", 7, 8, "symbol"),
        Token("It", 9, 11, "word"),
        Token("costs", 12, 17, "word"),
        Token("1,000.50", 18, 26, "number"),
        Token("now", 27, 30, "word"),
    ]


def test_contractions_are_split_into_stem_and_clitic():
    tokens = Tokenizer().tokenize("We can't, they're sure")
    assert tokens == [
        Token("We", 0, 2, "word"),
        Token("ca", 3, 5, "word"),
        Token("n't", 5, 8, "word"),
        Token(",", 8, 9, "symbol"),
        Token("they", 10, 14, "word"),
        Token("'re", 14, 17, "word"),
        Token("sure", 18, 22, "word"),
    ]


def test_fused_forms_and_typographic_apostrophes_are_split():
    tokens = Tokenizer().tokenize("I cannot, DON’T")
    assert tokens == [
        Token("I", 0, 1, "word"),
        Token("can", 2, 5, "word"),
        Token("not", 5, 8, "word"),
        Token(",", 8, 9, "symbol"),
        Token("DO", 10, 12, "word"),
        Token("N’T", 12, 15, "word"),
    ]


def test_spans_after_emoji_use_editor_offsets():
    tokens = Tokenizer().tokenize(f"Nice {GRIN} job")
    assert tokens == [
        Token("Nice", 0, 4, "word"),
        Token(GRIN, 5, 7, "symbol"),
        Token("job", 8, 11, "word"),
    ]


def test_clitic_spans_after_emoji_use_editor_offsets():
    tokens = Tokenizer().tokenize(f"{PARTY}{PARTY} won't")
    assert tokens == [
        Token(PARTY, 0, 2, "symbol"),
        Token(PARTY, 2, 4, "symbol"),
        Token("wo", 5, 7, "word"),
        Token("n't", 7, 10, "word"),
    ]


def test_url_is_one_token_without_trailing_punctuation():
    tokens = Tokenizer().tokenize("See https://ex.org/a?b=1.")
    assert tokens == [
        Token("See", 0, 3, "word"),
        Token("https://ex.org/a?b=1", 4, 24, "url"),
        Token(".", 24, 25, "symbol"),
    ]


def test_skipped_kinds_are_left_out():
    tokens = Tokenizer(skip_kinds={"symbol"}).tokenize("Wait... it's 5!")
    assert tokens == [
        Token("Wait", 0, 4, "word"),
        Token("it", 8, 10, "word"),
        Token("'s", 10, 12, "word"),
        Token("5", 13, 14, "number"),
    ]


def test_blank_text_gives_no_tokens():
    assert Tokenizer().tokenize("  \n\t ") == []
