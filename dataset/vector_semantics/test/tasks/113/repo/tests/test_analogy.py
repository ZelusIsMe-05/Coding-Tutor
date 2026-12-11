import pytest

from semblance.vectors import solve_analogy


def royal_counts():
    return {
        "king": {"royal": 2, "male": 2},
        "queen": {"royal": 2, "female": 2},
        "man": {"male": 2, "person": 2},
        "woman": {"female": 2, "person": 2},
        "boy": {"male": 2, "young": 2},
        "girl": {"female": 2, "young": 2},
    }


def test_classic_analogy_ranks_remaining_words():
    assert solve_analogy(royal_counts(), "man", "king", "woman") == ["queen", "girl", "boy"]


def test_top_n_truncates_the_ranking():
    assert solve_analogy(royal_counts(), "man", "king", "woman", top_n=1) == ["queen"]


def test_query_words_are_cleaned_like_the_rest_of_the_project():
    assert solve_analogy(royal_counts(), "Man's", "KING", "'Woman'") == ["queen", "girl", "boy"]


def test_placeholder_rows_are_never_proposed():
    counts = royal_counts()
    counts["<num>"] = {"royal": 2, "female": 2}
    assert solve_analogy(counts, "man", "king", "woman", top_n=2) == ["queen", "girl"]


def test_rare_contexts_are_damped_by_smoothing():
    counts = {
        "sofa": {"sit": 2},
        "couch": {"sit": 2},
        "lamp": {"flame": 1, "light": 3},
        "candle": {"flame": 1},
        "torch": {"light": 5},
    }
    assert solve_analogy(counts, "sofa", "couch", "lamp", top_n=2) == ["torch", "candle"]


def test_unknown_word_raises_key_error_with_cleaned_form():
    with pytest.raises(KeyError, match="duchess"):
        solve_analogy(royal_counts(), "man", "king", "Duchess's")


def test_top_n_below_one_is_rejected():
    with pytest.raises(ValueError):
        solve_analogy(royal_counts(), "man", "king", "woman", top_n=0)
