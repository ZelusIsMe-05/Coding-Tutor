from parsnip.tokenizer import Tokenizer


def test_url_and_email_stay_whole_mid_sentence():
    tok = Tokenizer()
    text = "Mail ana.r@post.example.org or visit https://ex.org/a?b=1."
    assert tok.annotate(text) == [
        ("Mail", "word"),
        ("ana.r@post.example.org", "email"),
        ("or", "word"),
        ("visit", "word"),
        ("https://ex.org/a?b=1", "url"),
        (".", "punct"),
    ]


def test_longer_span_wins_at_the_same_start():
    tok = Tokenizer()
    assert tok.annotate("Meet at 10:30 or 11.") == [
        ("Meet", "word"),
        ("at", "word"),
        ("10:30", "time"),
        ("or", "word"),
        ("11", "number"),
        (".", "punct"),
    ]


def test_exact_tie_goes_to_the_higher_ranked_label():
    tok = Tokenizer()
    assert tok.annotate("Founded in 1998 with 3,500 staff, closed 2011.") == [
        ("Founded", "word"),
        ("in", "word"),
        ("1998", "year"),
        ("with", "word"),
        ("3,500", "number"),
        ("staff", "word"),
        (",", "punct"),
        ("closed", "word"),
        ("2011", "year"),
        (".", "punct"),
    ]


def test_plain_text_keeps_contractions_and_punctuation_runs():
    tok = Tokenizer()
    text = "Well... a state-of-the-art tool — it can't fail!?"
    assert tok.annotate(text) == [
        ("Well", "word"),
        ("...", "punct"),
        ("a", "word"),
        ("state-of-the-art", "word"),
        ("tool", "word"),
        ("—", "punct"),
        ("it", "word"),
        ("can't", "word"),
        ("fail", "word"),
        ("!", "punct"),
        ("?", "punct"),
    ]


def test_only_configured_detectors_are_protected():
    tok = Tokenizer(protect=["hashtag"])
    assert tok.annotate("#nlp at 9:15 via @kim") == [
        ("#nlp", "hashtag"),
        ("at", "word"),
        ("9", "word"),
        (":", "punct"),
        ("15", "word"),
        ("via", "word"),
        ("@", "punct"),
        ("kim", "word"),
    ]


def test_spans_inside_a_kept_span_are_dropped():
    tok = Tokenizer()
    assert tok.annotate("Docs: www.site.org/#intro, ask @dev_team2024!") == [
        ("Docs", "word"),
        (":", "punct"),
        ("www.site.org/#intro", "url"),
        (",", "punct"),
        ("ask", "word"),
        ("@dev_team2024", "mention"),
        ("!", "punct"),
    ]


def test_blank_text_gives_no_tokens():
    tok = Tokenizer()
    assert tok.annotate("") == []
    assert tok.annotate("  \t ") == []
