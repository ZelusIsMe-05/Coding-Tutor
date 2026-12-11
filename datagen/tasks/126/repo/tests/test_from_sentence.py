import pytest

from tallyho.tally import SpanTally


def test_matching_label_and_text_is_a_true_positive():
    gold = [("PER", "Ada Lovelace"), ("LOC", "London")]
    predicted = [("PER", "Ada Lovelace"), ("ORG", "London")]
    assert SpanTally.from_sentence(gold, predicted) == SpanTally(tp=1, fp=1, fn=1)


def test_mentions_are_compared_in_canonical_form():
    gold = [("PER", "Barack Obama"), ("LOC", "the U.S."), ("ORG", "Coca-Cola")]
    predicted = [("per", "barack obama's"), ("LOC", "US"), ("ORG", "coca  cola")]
    assert SpanTally.from_sentence(gold, predicted) == SpanTally(tp=3, fp=0, fn=0)


def test_unscored_labels_are_ignored_on_both_sides():
    gold = [("MISC", "Olympics"), ("PER", "Bolt")]
    predicted = [("misc", "Games"), ("PER", "Bolt"), ("O", "ran")]
    assert SpanTally.from_sentence(gold, predicted) == SpanTally(tp=1, fp=0, fn=0)


def test_repeated_mentions_must_be_matched_repeatedly():
    gold = [("LOC", "Paris"), ("LOC", "Paris"), ("PER", "Hugo")]
    predicted = [("LOC", "Paris"), ("PER", "Hugo"), ("PER", "Hugo")]
    assert SpanTally.from_sentence(gold, predicted) == SpanTally(tp=2, fp=1, fn=1)


def test_mentions_that_canonicalize_to_nothing_are_dropped():
    gold = [("ORG", "The"), ("ORG", "NASA")]
    predicted = [("ORG", "N.A.S.A."), ("LOC", " - ")]
    assert SpanTally.from_sentence(gold, predicted) == SpanTally(tp=1, fp=0, fn=0)


def test_empty_sentence_tallies_add_up_to_corpus_counts():
    empty = SpanTally.from_sentence([], [])
    assert empty == SpanTally()
    first = SpanTally.from_sentence([("PER", "Ada")], [("PER", "ada.")])
    second = SpanTally.from_sentence([("LOC", "Rome")], [])
    total = sum([empty, first, second])
    assert total == SpanTally(tp=1, fp=0, fn=1)
    assert total.f1 == pytest.approx(2 / 3)
