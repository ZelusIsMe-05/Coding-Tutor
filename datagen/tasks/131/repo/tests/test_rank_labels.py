import math

import pytest

from labelwise.bayes import fit_naive_bayes, rank_labels
from labelwise.errors import EmptyDocumentError


def review_model():
    # tokens: pos -> great x2, fun, not_boring, acting (5); neg -> boring x2, plot, dull, film (5)
    # vocabulary of 8 words, alpha 1, so every likelihood is (count + 1) / 13; priors are 1/2
    texts = ["Great fun, not boring.", "great acting", "boring plot!", "dull and boring film"]
    labels = ["pos", "pos", "neg", "neg"]
    return fit_naive_bayes(texts, labels)


def test_scores_are_log_prior_plus_word_likelihoods():
    ranked = rank_labels(review_model(), "Great film")
    assert ranked == [
        ("pos", pytest.approx(math.log(0.5 * 3 / 13 * 1 / 13))),
        ("neg", pytest.approx(math.log(0.5 * 1 / 13 * 2 / 13))),
    ]


def test_negated_words_are_scored_as_their_own_features():
    ranked = rank_labels(review_model(), "Not boring at all!")
    assert ranked == [
        ("pos", pytest.approx(math.log(0.5 * 2 / 13))),
        ("neg", pytest.approx(math.log(0.5 * 1 / 13))),
    ]


def test_unknown_words_are_skipped_and_repeats_count():
    ranked = rank_labels(review_model(), "GREAT soundtrack; great!")
    assert ranked == [
        ("pos", pytest.approx(math.log(0.5 * (3 / 13) ** 2))),
        ("neg", pytest.approx(math.log(0.5 * (1 / 13) ** 2))),
    ]


def test_document_without_known_words_raises_empty_document_error():
    model = review_model()
    for text in ["", "The soundtrack was loud", "not great"]:
        with pytest.raises(EmptyDocumentError):
            rank_labels(model, text)


def test_label_priors_shift_the_scores():
    # pos: good x2, day (3 tokens, prior 2/3); neg: bad (1 token, prior 1/3); 3-word vocabulary
    model = fit_naive_bayes(["good", "good day", "bad"], ["pos", "pos", "neg"])
    assert rank_labels(model, "day") == [
        ("pos", pytest.approx(math.log(2 / 3 * 2 / 6))),
        ("neg", pytest.approx(math.log(1 / 3 * 1 / 4))),
    ]
    assert rank_labels(model, "bad") == [
        ("neg", pytest.approx(math.log(1 / 3 * 2 / 4))),
        ("pos", pytest.approx(math.log(2 / 3 * 1 / 6))),
    ]


def test_ties_are_broken_alphabetically():
    model = fit_naive_bayes(["red apple", "red cherry"], ["fruit", "berry"])
    ranked = rank_labels(model, "red")
    assert [label for label, _ in ranked] == ["berry", "fruit"]
    assert ranked[0][1] == pytest.approx(ranked[1][1])
    assert ranked[0][1] == pytest.approx(math.log(0.5 * 2 / 5))
