import pytest

from kenning.counts import BigramCounts
from kenning.predict import next_words


def make_counts(k=1.0):
    counts = BigramCounts(k=k)
    counts.observe_all([["the", "cat", "sat"], ["the", "dog", "ran"], ["a", "cat", "ran"]])
    return counts


def words_of(predictions):
    return [word for word, _ in predictions]


def probs_of(predictions):
    return [probability for _, probability in predictions]


def test_equal_probabilities_prefer_shorter_words():
    predictions = next_words(make_counts(), ["the"], k=4)
    assert words_of(predictions) == ["cat", "dog", "a", "ran"]
    assert probs_of(predictions) == pytest.approx([2 / 9, 2 / 9, 1 / 9, 1 / 9])


def test_empty_history_predicts_the_first_word():
    predictions = next_words(make_counts(), [], k=3)
    assert words_of(predictions) == ["the", "a", "cat"]
    assert probs_of(predictions) == pytest.approx([0.3, 0.2, 0.1])


def test_only_the_last_token_matters_and_case_is_ignored():
    predictions = next_words(make_counts(), ["A", "Cat"], k=2)
    assert words_of(predictions) == ["ran", "sat"]
    assert probs_of(predictions) == pytest.approx([2 / 9, 2 / 9])


def test_min_prob_drops_weak_words():
    predictions = next_words(make_counts(), ["the"], k=5, min_prob=0.2)
    assert words_of(predictions) == ["cat", "dog"]


def test_smoothing_constant_set_through_the_property_is_used():
    counts = make_counts()
    counts.k = 0.5
    predictions = next_words(counts, ["dog"], k=3)
    assert words_of(predictions) == ["ran", "a", "cat"]
    assert probs_of(predictions) == pytest.approx([1 / 3, 1 / 9, 1 / 9])


def test_unknown_context_ranks_the_whole_vocabulary_by_tie_rule():
    predictions = next_words(make_counts(), ["zebra"], k=10)
    assert words_of(predictions) == ["a", "cat", "dog", "ran", "sat", "the", "</s>"]
    assert probs_of(predictions) == pytest.approx([1 / 7] * 7)


def test_k_below_one_is_rejected():
    with pytest.raises(ValueError):
        next_words(make_counts(), ["the"], k=0)
