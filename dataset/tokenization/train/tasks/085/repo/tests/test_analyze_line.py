from whittle.lines import analyze_line


def test_contractions_follow_the_table_and_keep_casing():
    assert analyze_line("Don't PANIC, we won't!") == [
        ("Do", "do"), ("n't", "not"), ("PANIC", "panic"), (",", ","),
        ("we", "we"), ("wo", "will"), ("n't", "not"), ("!", "!"),
    ]


def test_less_common_contractions_use_the_table():
    assert analyze_line("Y'all: let's go, she'd say") == [
        ("Y", "you"), ("'all", "all"), (":", ":"), ("let", "let"), ("'s", "us"),
        ("go", "go"), (",", ","), ("she", "she"), ("'d", "would"), ("say", "say"),
    ]


def test_typographic_apostrophes_are_folded_before_splitting():
    assert analyze_line("They’re sure itʼs Ada’s") == [
        ("They", "they"), ("'re", "are"), ("sure", "sure"),
        ("it", "it"), ("'s", "is"), ("Ada's", "ada's"),
    ]


def test_urls_stay_whole_without_trailing_punctuation():
    assert analyze_line("See https://example.org/a?b=1. Or www.test.com)") == [
        ("See", "see"),
        ("https://example.org/a?b=1", "https://example.org/a?b=1"),
        (".", "."),
        ("Or", "or"),
        ("www.test.com", "www.test.com"),
        (")", ")"),
    ]


def test_keep_protects_contractions_in_any_case_or_apostrophe_style():
    assert analyze_line("I'm sure it's fine", keep=["ITʼS"]) == [
        ("I", "i"), ("'m", "am"), ("sure", "sure"), ("it's", "it's"), ("fine", "fine"),
    ]
    assert analyze_line("It’s ok", keep={"it's"}) == [("It's", "it's"), ("ok", "ok")]


def test_inner_apostrophes_and_hyphens_do_not_split_words():
    assert analyze_line("O'Neill's state-of-the-art rock_band") == [
        ("O'Neill's", "o'neill's"), ("state-of-the-art", "state-of-the-art"),
        ("rock", "rock"), ("_", "_"), ("band", "band"),
    ]


def test_blank_line_gives_no_tokens():
    assert analyze_line("   \t ") == []
