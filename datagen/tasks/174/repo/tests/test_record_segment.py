import math

import pytest

from bleuprint.corpus import CorpusBleu


def test_single_segment_gives_expected_precisions_and_bleu():
    scorer = CorpusBleu(max_order=2)
    scorer.record_segment("the cat sat on the mat", ["the cat is on the mat"])
    assert scorer.precisions() == pytest.approx([5 / 6, 3 / 5])
    assert scorer.length_ratio == pytest.approx(1.0)
    assert scorer.bleu == pytest.approx(100 * math.sqrt(5 / 6 * 3 / 5))


def test_closest_reference_length_and_clipping_over_references():
    scorer = CorpusBleu(max_order=2)
    scorer.record_segment("the the the cat", ["the the dog sat down now", "the cat"])
    # 'the' is clipped to 2, its highest count in any single reference (not the sum, 3);
    # lengths 6 and 2 are equally close to 4, so the shorter one counts.
    assert scorer.precisions() == pytest.approx([3 / 4, 2 / 3])
    assert scorer.length_ratio == pytest.approx(4 / 2)


def test_lengths_accumulate_over_segments_for_the_brevity_penalty():
    scorer = CorpusBleu(max_order=1)
    scorer.record_segment("a b c", ["a b c d"])
    scorer.record_segment("x y", ["x y z"])
    assert scorer.precisions() == pytest.approx([1.0])
    assert scorer.length_ratio == pytest.approx(5 / 7)
    assert scorer.bleu == pytest.approx(100 * math.exp(1 - 7 / 5))


def test_default_scorer_counts_up_to_four_grams():
    scorer = CorpusBleu()
    scorer.record_segment("the quick brown fox jumps", ["the quick brown fox leaps"])
    assert scorer.precisions() == pytest.approx([4 / 5, 3 / 4, 2 / 3, 1 / 2])
    assert scorer.bleu == pytest.approx(100 * 0.2 ** 0.25)


def test_case_handling_follows_the_lowercase_setting():
    strict = CorpusBleu(max_order=1)
    strict.record_segment("The Cat", ["the cat"])
    assert strict.precisions() == [0.0]

    folded = CorpusBleu(max_order=1, lowercase=True)
    folded.record_segment("The Cat", ["the CAT"])
    assert folded.precisions() == [1.0]

    switched = CorpusBleu(max_order=1)
    switched.lowercase = True
    switched.record_segment("The Cat", ["THE cat"])
    assert switched.precisions() == [1.0]


def test_hypothesis_shorter_than_an_order_adds_no_ngrams():
    scorer = CorpusBleu(max_order=3)
    scorer.record_segment("hello", ["hello world"])
    assert scorer.bleu == 0.0
    scorer.record_segment("good morning all", ["good morning all"])
    assert scorer.precisions() == pytest.approx([1.0, 1.0, 1.0])
    assert scorer.length_ratio == pytest.approx(4 / 5)
    assert scorer.bleu == pytest.approx(100 * math.exp(1 - 5 / 4))


def test_missing_references_are_rejected():
    scorer = CorpusBleu()
    with pytest.raises(ValueError):
        scorer.record_segment("a b c", [])
