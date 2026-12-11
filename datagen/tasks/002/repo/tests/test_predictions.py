import pytest

from wordcast.backoff import BackoffModel


def make_model():
    lines = ["The cat sat", "the cat ran", "The dog sat.", "a dog ran"]
    return BackoffModel.from_lines(lines, order=2)


def test_guesses_follow_the_sentence_history():
    predictions = list(make_model().iter_predictions(["the", "dog", "ran"], k=2))
    assert predictions == [
        (0, ["the", "a"], True),
        (1, ["cat", "dog"], True),
        (2, ["ran", "sat"], True),
    ]


def test_backed_off_words_fill_the_remaining_guesses():
    predictions = list(make_model().iter_predictions(["a", "dog", "sat"], k=3))
    assert predictions == [
        (0, ["the", "a", "cat"], True),
        (1, ["dog", "the", "cat"], True),
        (2, ["ran", "sat", "the"], True),
    ]


def test_unseen_words_are_misses_and_unseen_history_backs_off():
    predictions = list(make_model().iter_predictions(["the", "bird", "sat"], k=2))
    assert predictions == [
        (0, ["the", "a"], True),
        (1, ["cat", "dog"], False),
        (2, ["the", "cat"], False),
    ]


def test_backoff_penalty_is_the_models_own():
    sentences = [s.split() for s in ["i want tea", "i want coffee", "i want water", "i want juice", "you want tea"]]
    default = BackoffModel(order=2).fit(sentences)
    lenient = BackoffModel(order=2, alpha=1.0).fit(sentences)
    assert list(default.iter_predictions(["i", "want", "tea"]))[-1] == (2, ["tea", "coffee", "juice"], True)
    assert list(lenient.iter_predictions(["i", "want", "tea"]))[-1] == (2, ["tea", "want", "i"], True)


def test_k_below_one_is_rejected_when_iteration_starts():
    predictions = make_model().iter_predictions(["the", "cat"], k=0)
    with pytest.raises(ValueError):
        next(predictions)


def test_empty_sentence_yields_nothing():
    assert list(make_model().iter_predictions([])) == []
