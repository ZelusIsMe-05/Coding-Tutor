import pytest

from backstep.counts import NgramCounts
from backstep.discounts import UnknownDiscount
from backstep.scoring import backoff_score

SENTENCES = [["the", "cat", "sat"], ["the", "cat", "ran"], ["a", "dog", "sat"]]


@pytest.fixture
def counts():
    return NgramCounts.from_sentences(SENTENCES, order=3)


def test_seen_trigram_uses_relative_frequency(counts):
    assert backoff_score(counts, ("the", "cat", "sat")) == pytest.approx(0.5)


def test_seen_single_word_is_divided_by_corpus_size(counts):
    assert backoff_score(counts, ("dog",)) == pytest.approx(1 / 9)


def test_unseen_trigram_backs_off_with_default_penalty(counts):
    assert backoff_score(counts, ("a", "cat", "sat")) == pytest.approx(0.4 * 0.5)


def test_steep_discount_depends_on_the_order_backed_off_from(counts):
    # unseen trigram (1/3), unseen bigram (1/2), then 'ran' seen once in 9 tokens
    assert backoff_score(counts, ("sat", "the", "ran"), "steep") == pytest.approx(1 / 54)


def test_discount_names_ignore_case_and_accept_aliases(counts):
    assert backoff_score(counts, ("sat", "the", "ran"), " SB ") == pytest.approx(0.4 * 0.4 / 9)
    assert backoff_score(counts, ("dog", "cat"), "Soft") == pytest.approx(0.8 * 2 / 9)


def test_unseen_word_scores_zero(counts):
    assert backoff_score(counts, ("the", "cat", "zebra")) == 0.0


def test_unknown_discount_raises_registry_error(counts):
    with pytest.raises(UnknownDiscount):
        backoff_score(counts, ("the", "cat", "sat"), "kneser-ney")


def test_empty_ngram_is_rejected(counts):
    with pytest.raises(ValueError):
        backoff_score(counts, ())
