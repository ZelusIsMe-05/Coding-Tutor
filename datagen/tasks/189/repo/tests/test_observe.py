import pytest

from sluice.labels import OUT_OF_SPACE
from sluice.stream import RollingScorecard, StaleLabelError


def make_card(window=3):
    return RollingScorecard(["spam", "ham", "promo"], window=window)


def test_nothing_is_evicted_until_the_window_is_full():
    card = make_card()
    assert card.observe("spam", "spam") is None
    assert card.observe("ham", "spam") is None
    assert card.observe("ham", "ham") is None
    assert len(card) == 3
    assert card.count("ham", "spam") == 1


def test_full_window_evicts_the_oldest_observation():
    card = make_card()
    card.observe("spam", "spam")
    card.observe("ham", "spam")
    card.observe("ham", "ham")
    assert card.observe("promo", "promo") == ("spam", "spam")
    assert card.observe("promo", "ham") == ("ham", "spam")
    assert len(card) == 3
    assert card.count("spam", "spam") == 0
    assert card.count("ham", "spam") == 0
    assert card.count("promo", "promo") == 1


def test_scores_describe_only_the_recent_window():
    card = make_card(window=2)
    card.observe("spam", "spam")
    card.observe("spam", "ham")
    card.observe("ham", "ham")
    assert card.recall("spam") == 0.0
    assert card.precision("ham") == 0.5
    assert card.recall("ham") == 1.0


def test_prediction_outside_label_space_goes_to_the_out_of_space_column():
    card = make_card(window=5)
    assert card.observe("spam", "newsletter") is None
    assert card.matrix()["spam"] == {"ham": 0, "promo": 0, "spam": 0, OUT_OF_SPACE: 1}
    assert card.recall("spam") == 0.0
    assert len(card) == 1


def test_evicted_out_of_space_prediction_is_reported_under_the_reserved_name():
    card = make_card(window=1)
    card.observe("ham", "coupon")
    assert card.observe("ham", "ham") == ("ham", OUT_OF_SPACE)
    assert card.matrix()["ham"] == {"ham": 1, "promo": 0, "spam": 0, OUT_OF_SPACE: 0}


def test_unknown_gold_label_raises_and_records_nothing():
    card = make_card(window=2)
    card.observe("ham", "ham")
    with pytest.raises(StaleLabelError):
        card.observe("newsletter", "ham")
    with pytest.raises(StaleLabelError):
        card.observe(OUT_OF_SPACE, "ham")
    assert len(card) == 1
    assert card.count("ham", "ham") == 1
