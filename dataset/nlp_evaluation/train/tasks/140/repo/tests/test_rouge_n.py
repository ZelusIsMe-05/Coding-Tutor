import pytest

from precis.rouge import RougeScorer


def test_unigram_overlap_ignores_case_and_punctuation():
    scorer = RougeScorer()
    result = scorer.rouge_n("The cat sat on the mat.", "the cat, sat!", n=1)
    assert result == pytest.approx((1.0, 0.5, 2 / 3))


def test_plural_endings_are_stemmed_before_matching():
    scorer = RougeScorer()
    result = scorer.rouge_n("Two studies of classes", "One study of a class", n=1)
    assert result == pytest.approx((0.6, 0.75, 2 / 3))


def test_sentence_markup_tags_are_not_tokens():
    scorer = RougeScorer()
    reference = "<t> Rain fell . </t> <t> Roads closed . </t>"
    result = scorer.rouge_n(reference, "Rain fell and roads closed")
    assert result == pytest.approx((0.5, 2 / 3, 4 / 7))


def test_overlap_uses_clipped_counts():
    scorer = RougeScorer()
    result = scorer.rouge_n("the the cat", "the the the the", n=1)
    assert result == pytest.approx((0.5, 2 / 3, 4 / 7))


def test_texts_without_ngrams_score_zero():
    scorer = RougeScorer()
    assert scorer.rouge_n("rain fell", "rain", n=2) == (0.0, 0.0, 0.0)
    assert scorer.rouge_n("", "rain fell", n=1) == (0.0, 0.0, 0.0)


def test_stemming_follows_the_scorer_configuration():
    scorer = RougeScorer(stem=False)
    result = scorer.rouge_n("two studies", "two study", n=1)
    assert result == pytest.approx((0.5, 0.5, 0.5))


def test_order_below_one_is_rejected():
    with pytest.raises(ValueError):
        RougeScorer().rouge_n("a b", "a b", n=0)
