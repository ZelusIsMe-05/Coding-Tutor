import pytest

from likeness.metrics import UnknownMetric
from likeness.ranking import rank_candidates


def texts(matches):
    return [match.text for match in matches]


def test_default_metric_ranks_by_normalized_edit_similarity():
    result = rank_candidates("kitten", ["sitting", "mitten", "kitchen", "bitten", "kitten"])
    assert texts(result) == ["kitten", "bitten", "mitten", "kitchen", "sitting"]
    assert [match.score for match in result] == pytest.approx([1.0, 5 / 6, 5 / 6, 5 / 7, 4 / 7])


def test_equal_scores_prefer_the_shorter_candidate():
    result = rank_candidates("abcd", ["abcdxyzw", "abxy", "ab"])
    assert texts(result) == ["ab", "abxy", "abcdxyzw"]
    assert [match.score for match in result] == pytest.approx([0.5, 0.5, 0.5])


def test_metric_alias_is_resolved_ignoring_case_and_spaces():
    result = rank_candidates("night", ["nacht", "nights", "light"], metric=" Bigram ", cutoff=0.5)
    assert texts(result) == ["nights", "light"]
    assert [match.score for match in result] == pytest.approx([8 / 9, 0.75])


def test_unknown_metric_raises_the_registry_error():
    with pytest.raises(UnknownMetric):
        rank_candidates("abc", ["abd"], metric="soundex")


def test_duplicates_are_scored_once_and_limit_truncates():
    result = rank_candidates("kitten", ["mitten", "kitchen", "bitten", "mitten"], limit=2)
    assert texts(result) == ["bitten", "mitten"]


def test_cutoff_outside_unit_interval_is_rejected():
    with pytest.raises(ValueError):
        rank_candidates("abc", ["abd"], cutoff=1.5)


def test_no_candidates_give_an_empty_list():
    assert rank_candidates("abc", []) == []
