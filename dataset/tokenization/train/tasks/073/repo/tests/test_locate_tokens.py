from quipu.tokenizer import Tokenizer


def test_contractions_get_separate_spans():
    tokens = Tokenizer().locate_tokens("They can't stay")
    assert tokens == [("they", 0, 4), ("ca", 5, 7), ("n't", 7, 10), ("stay", 11, 15)]


def test_url_is_replaced_by_the_configured_mask():
    tokens = Tokenizer(url_mask="[LINK]").locate_tokens("Read https://ex.org/Page.")
    assert tokens == [("read", 0, 4), ("[LINK]", 5, 24), (".", 24, 25)]


def test_default_mask_covers_a_www_address():
    tokens = Tokenizer().locate_tokens("see www.example.com")
    assert tokens == [("see", 0, 3), ("<url>", 4, 19)]


def test_unmasked_url_is_kept_exactly_as_written():
    tokens = Tokenizer(url_mask=None).locate_tokens("Docs: https://Ex.org/ReadMe")
    assert tokens == [("docs", 0, 4), (":", 4, 5), ("https://Ex.org/ReadMe", 6, 27)]


def test_acronyms_keep_their_capitals_while_other_words_fold():
    tokens = Tokenizer().locate_tokens("NASA's rover met The ESA")
    assert tokens == [
        ("NASA", 0, 4),
        ("'s", 4, 6),
        ("rover", 7, 12),
        ("met", 13, 16),
        ("the", 17, 20),
        ("ESA", 21, 24),
    ]


def test_punctuation_can_be_dropped():
    tokens = Tokenizer(keep_punct=False).locate_tokens("Wait... it's 3.5 km!")
    assert tokens == [("wait", 0, 4), ("it", 8, 10), ("'s", 10, 12), ("3.5", 13, 16), ("km", 17, 19)]


def test_case_is_preserved_when_folding_is_off():
    tokens = Tokenizer(lowercase=False).locate_tokens("We'll see, Ann")
    assert tokens == [("We", 0, 2), ("'ll", 2, 5), ("see", 6, 9), (",", 9, 10), ("Ann", 11, 14)]
