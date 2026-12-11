import pytest

from docket.classifiers import LogisticScorer, MultinomialNB, UnknownLabel

LABELS = ["negative", "neutral", "positive"]


def make_scorer():
    return LogisticScorer(
        LABELS,
        aliases={"neg": "negative", "pos": "positive", "+": "positive"},
        weights={
            "negative": {"awful": 2.0, "dull": 1.0},
            "neutral": {"okay": 1.5},
            "positive": {"great": 2.0, "fun": 1.0},
        },
    )


def test_counts_gold_rows_against_predicted_columns():
    grid = make_scorer().confusion_grid(
        ["A great, fun film!", "Awful and dull.", "It was okay", "great acting"],
        ["positive", "negative", "positive", "positive"],
    )
    assert grid == [[1, 0, 0], [0, 0, 0], [0, 1, 2]]


def test_gold_aliases_and_case_are_resolved():
    grid = make_scorer().confusion_grid(
        ["fun times", "dull plot", "great", "okay then"],
        ["POS", "neg", "+", "Neutral"],
    )
    assert grid == [[1, 0, 0], [0, 1, 0], [0, 0, 2]]


def test_gold_may_be_integer_codes():
    assert make_scorer().confusion_grid(["dull", "okay"], [0, 2]) == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]


def test_score_ties_go_to_the_smaller_code():
    grid = make_scorer().confusion_grid(["great but awful", "nothing here"], ["positive", "neutral"])
    assert grid == [[0, 0, 0], [1, 0, 0], [1, 0, 0]]


def test_unknown_gold_label_raises_the_project_error():
    scorer = make_scorer()
    with pytest.raises(UnknownLabel):
        scorer.confusion_grid(["great"], ["mixed"])
    with pytest.raises(UnknownLabel):
        scorer.confusion_grid(["great"], [3])


def test_skipped_texts_still_leave_a_full_size_grid():
    scorer = make_scorer()
    grid = scorer.confusion_grid(["great", "dull", "okay"], ["mixed", 7, "Neg"], skip_unknown=True)
    assert grid == [[0, 1, 0], [0, 0, 0], [0, 0, 0]]
    assert scorer.confusion_grid([], []) == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        make_scorer().confusion_grid(["great", "dull"], ["positive"])


def test_works_for_a_fitted_naive_bayes_model():
    model = MultinomialNB(["ham", "spam"], aliases={"junk": "spam"})
    model.fit(
        ["win cash now", "cash prize win", "meeting at noon", "lunch at noon"],
        ["spam", "junk", "ham", "ham"],
    )
    grid = model.confusion_grid(["Win a prize!", "noon meeting", "cash lunch"], ["spam", "ham", "ham"])
    assert grid == [[1, 1], [0, 1]]
