import math

import pytest

from presage.lm import EOS, AddKBigram, LanguageModel, rescore_hypotheses


def voice_model():
    corpus = ["call mom now", "call dad now", "now"]
    return AddKBigram([line.split() for line in corpus], k=0.5)


class FixedUnigram(LanguageModel):
    """A context-free model with a fixed probability per word."""

    order = 1

    def __init__(self, probabilities):
        self.probabilities = probabilities

    def logprob(self, word, context):
        return math.log(self.probabilities[word])


def test_scores_are_whole_sentence_log_probabilities_after_length_penalty():
    # P(now) = 3/11 * 7/11 = 21/121, one token.
    # P(call mom now) = 5/11 * 1/3 * 3/7 * 7/11 = 5/121, three tokens.
    result = rescore_hypotheses(voice_model(), ["call mom now", "now"])
    assert [hypothesis for hypothesis, _ in result] == ["now", "call mom now"]
    assert result[0][1] == pytest.approx(-1.751268, abs=1e-6)
    assert result[1][1] == pytest.approx(-2.681209, abs=1e-6)


def test_hypotheses_are_ranked_best_first():
    result = rescore_hypotheses(voice_model(), ["mom now", "call now", "call mom now", "now"])
    assert [hypothesis for hypothesis, _ in result] == ["now", "call mom now", "call now", "mom now"]


def test_equal_scores_keep_their_input_order():
    model = voice_model()
    first = rescore_hypotheses(model, ["call dad now", "call mom now"])
    second = rescore_hypotheses(model, ["call mom now", "call dad now"])
    assert [hypothesis for hypothesis, _ in first] == ["call dad now", "call mom now"]
    assert [hypothesis for hypothesis, _ in second] == ["call mom now", "call dad now"]
    assert first[0][1] == first[1][1]


def test_top_keeps_only_the_best_pairs():
    result = rescore_hypotheses(voice_model(), ["mom now", "call now", "call mom now", "now"], top=2)
    assert [hypothesis for hypothesis, _ in result] == ["now", "call mom now"]


def test_any_language_model_subclass_can_be_used():
    model = FixedUnigram({"yes": 0.5, "no": 0.25, EOS: 0.5})
    result = rescore_hypotheses(model, ["yes  no"])
    # log(0.5 * 0.25 * 0.5) = log(1/16) over two tokens
    assert result == [("yes  no", pytest.approx(-2.527653, abs=1e-6))]


def test_empty_hypothesis_and_non_positive_top_are_rejected():
    model = voice_model()
    with pytest.raises(ValueError):
        rescore_hypotheses(model, ["now", "   "])
    with pytest.raises(ValueError):
        rescore_hypotheses(model, ["now"], top=0)
