import pytest

from gistscore.errors import ShortReferenceError
from gistscore.rouge import RougeN


def test_bigram_scores_against_a_single_reference():
    result = RougeN().score("the cat sat on the mat", ["the cat sat"])
    assert result.recall == pytest.approx(1.0)
    assert result.precision == pytest.approx(0.4)
    assert tuple(result) == pytest.approx((1.0, 0.4, 0.8 / 1.4))


def test_tokens_ignore_case_and_punctuation():
    result = RougeN(n=1).score("The cat, sat!", ["the cat sat"])
    assert tuple(result) == pytest.approx((1.0, 1.0, 1.0))


def test_matches_are_clipped_by_reference_counts():
    result = RougeN(n=1).score("the the the cat", ["the cat"])
    assert tuple(result) == pytest.approx((1.0, 0.5, 2 / 3))


def test_f_score_uses_the_scorer_beta():
    result = RougeN(n=1, beta=2.0).score("a b c d", ["a b"])
    assert result.f_beta == pytest.approx(2.5 / 3)
    assert tuple(result) == pytest.approx((1.0, 0.5, 2.5 / 3))


def test_best_reference_wins_and_ties_keep_the_earliest():
    scorer = RougeN(n=1)
    best = scorer.score("the cat sat down", ["dogs bark loudly", "the cat sat"])
    assert tuple(best) == pytest.approx((1.0, 0.75, 1.5 / 1.75))
    assert tuple(scorer.score("a b", ["a b c d", "a"])) == pytest.approx((0.5, 1.0, 2 / 3))
    assert tuple(scorer.score("a b", ["a", "a b c d"])) == pytest.approx((1.0, 0.5, 2 / 3))


def test_reference_without_ngrams_raises_short_reference_error():
    with pytest.raises(ShortReferenceError) as excinfo:
        RougeN(n=2).score("the cat sat", ["the cat", "cat"])
    assert excinfo.value.position == 1


def test_missing_references_and_empty_candidate():
    scorer = RougeN()
    with pytest.raises(ValueError):
        scorer.score("the cat sat", [])
    assert tuple(scorer.score("", ["the cat sat"])) == pytest.approx((0.0, 0.0, 0.0))
