import pytest

from splinter.lexer import RegexTokenizer, Rule

INITIALS = Rule("initials", r"(?:[A-Za-z]\.){2,}", priority=35)
DEFAULT_ORDER = ("url", "email", "emoticon", "number", "word", "punct")


def pairs(tokens):
    return [(token.text, token.kind) for token in tokens]


def test_new_rule_outranks_built_ins_with_higher_priority_values():
    tok = RegexTokenizer()
    with tok.extra_rules(INITIALS):
        assert pairs(tok.tokens("See e.g. page 4.")) == [
            ("See", "word"),
            ("e.g.", "initials"),
            ("page", "word"),
            ("4", "number"),
            (".", "punct"),
        ]


def test_new_rule_yields_to_built_ins_with_lower_priority_values():
    tok = RegexTokenizer()
    with tok.extra_rules(INITIALS):
        assert pairs(tok.tokens("Mail j.r.smith@x.io now")) == [
            ("Mail", "word"),
            ("j.r.smith@x.io", "email"),
            ("now", "word"),
        ]


def test_old_and_new_rules_are_tried_in_precedence_order():
    tok = RegexTokenizer()
    clock = Rule("clock", r"\d{1,2}:\d{2}", priority=38)
    hashtag = Rule("hashtag", r"#\w+", priority=60)
    with tok.extra_rules(hashtag, clock) as extended:
        assert extended is tok
        assert tok.rule_names == ("url", "email", "emoticon", "clock", "number", "word", "hashtag", "punct")
        assert pairs(tok.tokens("Meet at 10:30 #nlp :)")) == [
            ("Meet", "word"),
            ("at", "word"),
            ("10:30", "clock"),
            ("#nlp", "hashtag"),
            (":)", "emoticon"),
        ]


def test_rule_with_an_installed_name_replaces_it():
    tok = RegexTokenizer()
    hyphenated = Rule("word", r"\w+(?:[-'’]\w+)*", priority=50)
    with tok.extra_rules(hyphenated):
        assert tok.rule_names == DEFAULT_ORDER
        assert pairs(tok.tokens("a well-known e-mail")) == [
            ("a", "word"),
            ("well-known", "word"),
            ("e-mail", "word"),
        ]
    assert pairs(tok.tokens("well-known")) == [("well", "word"), ("-", "punct"), ("known", "word")]


def test_previous_rules_return_even_when_the_block_raises():
    tok = RegexTokenizer()
    with pytest.raises(RuntimeError):
        with tok.extra_rules(Rule("hashtag", r"#\w+", priority=60)):
            assert pairs(tok.tokens("#nlp")) == [("#nlp", "hashtag")]
            raise RuntimeError("stop")
    assert tok.rule_names == DEFAULT_ORDER
    assert pairs(tok.tokens("#nlp")) == [("#", "punct"), ("nlp", "word")]


def test_missing_or_repeated_rules_are_rejected():
    tok = RegexTokenizer()
    with pytest.raises(ValueError):
        with tok.extra_rules():
            pass
    with pytest.raises(ValueError):
        with tok.extra_rules(Rule("tag", r"#\w+", 60), Rule("tag", r"@\w+", 60)):
            pass
    assert tok.rule_names == DEFAULT_ORDER
