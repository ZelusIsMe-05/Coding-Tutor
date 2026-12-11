import math

import pytest

from gramophone.model import NgramModel, UnknownSmoother, registered

TRAIN = [["a", "b"], ["a", "c"], ["b"]]


def bigram_model():
    return NgramModel(order=2).fit(TRAIN)


def test_laplace_cross_entropy_of_one_sentence():
    # p(a|<bos>) = 3/7, p(b|a) = 2/6, p(<eos>|b) = 3/6
    assert bigram_model().cross_entropy([["a", "b"]]) == pytest.approx((1 + math.log2(7)) / 3)


def test_losses_are_averaged_over_all_tokens_of_all_sentences():
    # 3 predictions for "a b" and 2 for "b", pooled together
    value = bigram_model().cross_entropy([["a", "b"], ["b"]], smoothing="laplace")
    assert value == pytest.approx((1 + 2 * math.log2(7)) / 5)


def test_trigram_model_pads_with_two_start_markers():
    model = NgramModel(order=3).fit(TRAIN)
    # p(a|<bos>,<bos>) = 3/7, p(c|<bos>,a) = 2/6, p(<eos>|a,c) = 2/5
    expected = (math.log2(7) + math.log2(5) - 1) / 3
    assert model.cross_entropy([["a", "c"]]) == pytest.approx(expected)


def test_aliases_resolve_case_insensitively():
    model = bigram_model()
    assert model.cross_entropy([["a", "b"]], smoothing="MLE") == pytest.approx((math.log2(1.5) + 1) / 3)
    assert model.cross_entropy([["a", "b"]], smoothing="Add-One") == pytest.approx((1 + math.log2(7)) / 3)


def test_plugged_in_smoother_is_used_through_the_registry():
    model = bigram_model()
    calls = []

    def spy(m, context, word):
        calls.append((context, word))
        return 0.25

    with registered("spy", spy):
        assert model.cross_entropy([["b", "a"]], smoothing="spy") == pytest.approx(2.0)
    assert sorted(calls) == sorted([(("<bos>",), "b"), (("b",), "a"), (("a",), "<eos>")])


def test_zero_probability_gives_infinity():
    assert bigram_model().cross_entropy([["c", "a"]], smoothing="unsmoothed") == math.inf


def test_unknown_smoothing_name_raises_lookup_error():
    with pytest.raises(UnknownSmoother):
        bigram_model().cross_entropy([["a", "b"]], smoothing="kneser-ney")


def test_no_sentences_is_rejected():
    with pytest.raises(ValueError):
        bigram_model().cross_entropy([])
