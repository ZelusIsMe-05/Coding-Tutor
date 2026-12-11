import math

import pytest

from foretell.bigrams import UnscorableBigram, count_ngrams, surprisal_profile

SENTENCES = [["the", "cat", "sat"], ["the", "dog", "sat"], ["a", "cat", "ran"]]


@pytest.fixture
def counts():
    return count_ngrams(SENTENCES)


def split(profile):
    return [token for token, _ in profile], [bits for _, bits in profile]


def test_mle_profile_covers_every_token_and_the_end_marker(counts):
    unigrams, bigrams = counts
    tokens, bits = split(surprisal_profile(unigrams, bigrams, ["The", "cat", "sat"], method="mle"))
    assert tokens == ["the", "cat", "sat", "<eos>"]
    assert bits == pytest.approx([math.log2(3 / 2), 1.0, 1.0, 0.0])


def test_default_method_is_add_one_over_predictable_types(counts):
    unigrams, bigrams = counts
    tokens, bits = split(surprisal_profile(unigrams, bigrams, ["a", "dog"]))
    assert tokens == ["a", "dog", "<eos>"]
    # 8 unigram types, '<bos>' is never predicted: V = 7
    assert bits == pytest.approx([math.log2(10 / 2), 3.0, 3.0])


def test_registered_lidstone_estimator_is_used(counts):
    unigrams, bigrams = counts
    tokens, bits = split(surprisal_profile(unigrams, bigrams, ["the", "cat"], method="lidstone"))
    assert tokens == ["the", "cat", "<eos>"]
    assert bits == pytest.approx([math.log2(3.7 / 2.1), math.log2(2.7 / 1.1), math.log2(27)])


def test_empty_sentence_only_scores_the_end_marker(counts):
    unigrams, bigrams = counts
    tokens, bits = split(surprisal_profile(unigrams, bigrams, []))
    assert tokens == ["<eos>"]
    assert bits == pytest.approx([math.log2(10)])


def test_zero_probability_raises_unscorable_bigram(counts):
    unigrams, bigrams = counts
    with pytest.raises(UnscorableBigram):
        surprisal_profile(unigrams, bigrams, ["the", "ran"], method="mle")
    with pytest.raises(UnscorableBigram):
        surprisal_profile(unigrams, bigrams, ["zebra"], method="mle")


def test_unknown_method_is_rejected_by_name(counts):
    unigrams, bigrams = counts
    with pytest.raises(ValueError, match="kneser-ney"):
        surprisal_profile(unigrams, bigrams, ["the", "cat"], method="kneser-ney")
