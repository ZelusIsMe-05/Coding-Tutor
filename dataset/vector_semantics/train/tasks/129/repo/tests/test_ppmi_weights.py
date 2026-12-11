import math

import pytest

from sememe.cells import cell_key, count_cells, dumps_counts, loads_counts
from sememe.weights import ppmi_weights


def beverage_counts():
    # (context, target) -> count; contexts and targets are disjoint word sets.
    return {
        cell_key("drink", "coffee"): 4,
        cell_key("hot", "coffee"): 1,
        cell_key("drink", "tea"): 2,
        cell_key("hot", "tea"): 3,
        cell_key("green", "tea"): 2,
    }


def test_rows_are_target_words_and_columns_are_context_words():
    # total 12; coffee 5, tea 7; drink 6, hot 4, green 2
    weights = ppmi_weights(beverage_counts(), alpha=1.0)
    assert set(weights) == {"coffee", "tea"}
    assert set(weights["coffee"]) == {"drink"}
    assert set(weights["tea"]) == {"hot", "green"}
    assert weights["coffee"]["drink"] == pytest.approx(math.log2(1.6))      # 4*12 / (5*6)
    assert weights["tea"]["hot"] == pytest.approx(math.log2(9 / 7))         # 3*12 / (7*4)
    assert weights["tea"]["green"] == pytest.approx(math.log2(12 / 7))      # 2*12 / (7*2)


def test_context_totals_are_smoothed_by_alpha():
    weights = ppmi_weights(beverage_counts())
    smoothed_total = 6 ** 0.75 + 4 ** 0.75 + 2 ** 0.75
    assert set(weights) == {"coffee", "tea"}
    assert set(weights["coffee"]) == {"drink"}
    assert weights["coffee"]["drink"] == pytest.approx(math.log2(4 * smoothed_total / (5 * 6 ** 0.75)))
    assert weights["tea"]["hot"] == pytest.approx(math.log2(3 * smoothed_total / (7 * 4 ** 0.75)))
    assert weights["tea"]["green"] == pytest.approx(math.log2(2 * smoothed_total / (7 * 2 ** 0.75)))
    assert weights["coffee"]["drink"] == pytest.approx(0.80007, abs=1e-4)


def test_min_count_drops_cells_before_totals():
    # without ("hot", "coffee"): total 11; coffee 4, tea 7; drink 6, hot 3, green 2
    weights = ppmi_weights(beverage_counts(), alpha=1.0, min_count=2)
    assert weights == {
        "coffee": {"drink": pytest.approx(math.log2(11 / 6))},
        "tea": {"hot": pytest.approx(math.log2(11 / 7)), "green": pytest.approx(math.log2(11 / 7))},
    }


def test_targets_without_positive_association_are_omitted():
    counts = {
        cell_key("left", "even"): 4,
        cell_key("right", "even"): 4,
        cell_key("left", "west"): 3,
        cell_key("right", "west"): 1,
        cell_key("left", "east"): 1,
        cell_key("right", "east"): 3,
    }
    # "even" follows the context distribution exactly, so its PMI is 0 everywhere.
    weights = ppmi_weights(counts)
    assert weights == {
        "west": {"left": pytest.approx(math.log2(1.5))},
        "east": {"right": pytest.approx(math.log2(1.5))},
    }


def test_counts_from_sentences_survive_a_json_round_trip():
    sentences = [["strong", "coffee"], ["green", "tea"], ["strong", "tea"]]
    counts = loads_counts(dumps_counts(count_cells(sentences, window=1, contexts={"strong", "green"})))
    weights = ppmi_weights(counts, alpha=1.0)
    assert weights == {
        "coffee": {"strong": pytest.approx(math.log2(1.5))},
        "tea": {"green": pytest.approx(math.log2(1.5))},
    }


def test_empty_or_fully_filtered_counts_give_empty_result():
    assert ppmi_weights({}) == {}
    assert ppmi_weights(beverage_counts(), min_count=5) == {}


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        ppmi_weights(beverage_counts(), alpha=0.0)
    with pytest.raises(ValueError):
        ppmi_weights(beverage_counts(), alpha=1.5)
    with pytest.raises(ValueError):
        ppmi_weights(beverage_counts(), min_count=0)
