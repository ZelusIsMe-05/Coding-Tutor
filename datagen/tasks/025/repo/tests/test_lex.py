import pytest

from morsel.guards import LexError
from morsel.lexer import Lexer


def test_urls_emails_and_negative_clitics():
    tokens = Lexer().lex("Don't email ann@morsel.dev or visit https://morsel.dev/docs.")
    assert tokens == [
        ("word", "Do"),
        ("clitic", "n't"),
        ("word", "email"),
        ("email", "ann@morsel.dev"),
        ("word", "or"),
        ("word", "visit"),
        ("url", "https://morsel.dev/docs"),
        ("punct", "."),
    ]


def test_typographic_marks_are_folded_before_matching():
    tokens = Lexer().lex("They’re here…")
    assert tokens == [("word", "They"), ("clitic", "'re"), ("word", "here"), ("punct", "...")]


def test_digits_and_letters_come_from_separate_rules():
    tokens = Lexer().lex("2nd place: 1,250.75 pts")
    assert tokens == [
        ("number", "2"),
        ("word", "nd"),
        ("word", "place"),
        ("punct", ":"),
        ("number", "1,250.75"),
        ("word", "pts"),
    ]


def test_earlier_rule_wins_over_longer_match_at_same_position():
    lexer = Lexer([("sigil", r"[#@]"), ("tag", r"[#@]\w+"), ("word", r"\w+")])
    assert lexer.lex("#nlp @ana") == [("sigil", "#"), ("word", "nlp"), ("sigil", "@"), ("word", "ana")]


def test_blank_input_gives_no_tokens():
    assert Lexer().lex("  \n\t ") == []


def test_non_string_input_is_rejected_with_its_code():
    with pytest.raises(LexError) as excinfo:
        Lexer().lex(b"raw bytes")
    assert excinfo.value.code == "M101"


def test_control_character_is_reported_with_position():
    with pytest.raises(LexError) as excinfo:
        Lexer().lex("ring\x07ring")
    assert excinfo.value.code == "M103"
    assert "U+0007 at offset 4" in str(excinfo.value)


def test_overlong_input_is_rejected_before_lexing():
    with pytest.raises(LexError) as excinfo:
        Lexer().lex("ab " * 700)
    assert excinfo.value.code == "M102"
