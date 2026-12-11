from datetime import date, datetime, timedelta

from tickword.anchors import AnchorRegistry
from tickword.tokenizer import StampTokenizer

FRIDAY = date(2024, 3, 1)


def test_alias_becomes_day_token():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("C u 2moro!!", FRIDAY) == ["c", "u", "<date:2024-03-02>", "!!"]


def test_two_word_alias_becomes_one_token():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("Moved to nxt wk.", FRIDAY) == ["moved", "to", "<date:2024-03-08>", "."]


def test_two_word_expression_wins_over_single_word():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("Back tomorrow week", FRIDAY) == ["back", "<date:2024-03-09>"]


def test_stretched_word_is_folded_before_lookup():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("TOMORRROW is Sooo far", FRIDAY) == ["<date:2024-03-02>", "is", "soo", "far"]


def test_zero_day_offset_resolves_to_today():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("Due today, not yesterday", FRIDAY) == [
        "due", "<date:2024-03-01>", ",", "not", "<date:2024-02-29>",
    ]


def test_datetime_reference_uses_its_calendar_day():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("tmrw", datetime(2024, 2, 28, 23, 59)) == ["<date:2024-02-29>"]


def test_custom_registry_replaces_the_default_one():
    registry = AnchorRegistry()
    registry.register("demain", timedelta(days=1))
    registry.register("après demain", timedelta(days=2), aliases=("apres demain",))
    tokenizer = StampTokenizer(registry)
    assert tokenizer.stamp("Après demain ou demain, pas tomorrow", date(2024, 12, 30)) == [
        "<date:2025-01-01>", "ou", "<date:2024-12-31>", ",", "pas", "tomorrow",
    ]


def test_contractions_and_urls_stay_whole():
    tokenizer = StampTokenizer()
    assert tokenizer.stamp("Don't forget https://ex.org/tmrw-plan tmrw...", FRIDAY) == [
        "don't", "forget", "https://ex.org/tmrw-plan", "<date:2024-03-02>", "...",
    ]
