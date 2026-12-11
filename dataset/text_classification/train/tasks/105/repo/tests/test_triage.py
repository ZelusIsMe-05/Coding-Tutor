import itertools

import pytest

from chaffer.model import BinaryNB
from chaffer.triage import triage_stream


def make_model():
    return BinaryNB(
        prior_bits=-1.0,
        token_bits={"free": 2.0, "prize": 3.0, "<num>": 1.0, "meeting": -2.0, "agenda": -1.0},
    )


def test_messages_are_labelled_in_input_order():
    messages = [
        ("m1", "FREE prize!!"),
        ("m2", "Meeting agenda for Monday"),
        ("m3", "free lunch"),
        ("m4", "free, free, FREE"),
    ]
    verdicts = list(triage_stream(messages, make_model()))
    assert [(doc_id, label) for doc_id, label, _ in verdicts] == [
        ("m1", "spam"),
        ("m2", "ham"),
        ("m3", "hold"),
        ("m4", "spam"),
    ]
    assert [p for _, _, p in verdicts] == pytest.approx([16 / 17, 1 / 17, 2 / 3, 32 / 33])


def test_scores_are_log_odds_in_bits():
    verdicts = list(triage_stream([("m3", "free lunch")], make_model(), low=0.3, high=0.7))
    assert verdicts == [("m3", "hold", pytest.approx(2 / 3))]


def test_digit_runs_share_one_feature_and_thresholds_are_inclusive():
    messages = [("x", "Claim your 500 free"), ("y", "Meeting at 9am")]
    verdicts = list(triage_stream(messages, make_model()))
    assert verdicts == [
        ("x", "spam", pytest.approx(0.8)),
        ("y", "ham", pytest.approx(0.2)),
    ]


def test_messages_without_features_are_skipped():
    messages = [("a", "To the..."), ("b", "free prize"), ("c", "   "), ("d", "I a")]
    verdicts = list(triage_stream(messages, make_model()))
    assert verdicts == [("b", "spam", pytest.approx(16 / 17))]


def test_works_lazily_on_an_endless_stream():
    def endless():
        for i in itertools.count():
            yield f"m{i}", ("free prize" if i % 2 == 0 else "meeting agenda")

    first = list(itertools.islice(triage_stream(endless(), make_model()), 3))
    assert [(doc_id, label) for doc_id, label, _ in first] == [("m0", "spam"), ("m1", "ham"), ("m2", "spam")]


def test_invalid_thresholds_are_rejected():
    with pytest.raises(ValueError):
        next(triage_stream([("a", "free prize")], make_model(), low=0.8, high=0.8))
    with pytest.raises(ValueError):
        next(triage_stream([("a", "free prize")], make_model(), low=-0.1, high=0.5))
