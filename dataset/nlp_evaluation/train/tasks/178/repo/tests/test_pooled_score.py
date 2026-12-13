import pytest

from glyphscore.chrf import CharGramScorer


def test_identical_output_scores_one_hundred():
    scorer = CharGramScorer()
    assert scorer.pooled_score(["the cat sat", "on the mat"], ["the cat sat", "on the mat"]) == pytest.approx(100.0)


def test_whitespace_is_not_part_of_any_ngram():
    scorer = CharGramScorer.from_signature("chrF|nc:2")
    assert scorer.pooled_score(["thecat"], ["the  cat\n"]) == pytest.approx(100.0)


def test_recall_weighs_more_than_precision():
    scorer = CharGramScorer.from_signature("chrF|nc:1")
    assert scorer.pooled_score(["ab"], ["abcd"]) == pytest.approx(500 / 9)
    assert scorer.pooled_score(["abcd"], ["ab"]) == pytest.approx(250 / 3)


def test_statistics_are_pooled_over_segments():
    scorer = CharGramScorer.from_signature("chrF|nc:1")
    assert scorer.pooled_score(["abc", "ab"], ["abc", "abcde"]) == pytest.approx(2500 / 37)


def test_matches_are_clipped_by_reference_counts():
    scorer = CharGramScorer.from_signature("chrF|nc:1")
    assert scorer.pooled_score(["aaaa"], ["ab"]) == pytest.approx(125 / 3)


def test_every_order_up_to_the_scorer_maximum_counts_equally():
    assert CharGramScorer.from_signature("chrF|nc:2").pooled_score(["abc"], ["abd"]) == pytest.approx(175 / 3)
    assert CharGramScorer().pooled_score(["abc"], ["abd"]) == pytest.approx(175 / 9)
    assert CharGramScorer.from_signature("chrF|nc:3").pooled_score(["ab"], ["ab"]) == pytest.approx(200 / 3)


def test_empty_or_misaligned_input_is_rejected():
    scorer = CharGramScorer()
    with pytest.raises(ValueError):
        scorer.pooled_score([], [])
    with pytest.raises(ValueError):
        scorer.pooled_score(["a cat"], ["a cat", "a dog"])
