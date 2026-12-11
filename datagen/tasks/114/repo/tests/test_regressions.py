import pytest

from verdict.paired import PairedComparison

ROWS = [
    ("s1", 0.5, 0.75),
    ("s2", 0.75, 0.5),
    ("s3", 0.875, 0.25),
    ("s4", 0.5, 0.5),
    ("s5", 1.0, 0.875),
    ("s6", 0.625, 0.125),
]


def test_largest_drops_come_first():
    comparison = PairedComparison("chrf")
    assert comparison.worst_regressions(ROWS) == [("s3", -0.625), ("s6", -0.5), ("s2", -0.25)]


def test_equal_drops_keep_row_order_when_truncated():
    rows = [("a", 0.5, 0.25), ("b", 0.75, 0.25), ("c", 1.0, 0.75), ("d", 0.25, 0.0)]
    comparison = PairedComparison("chrf")
    assert comparison.worst_regressions(rows, k=3) == [("b", -0.5), ("a", -0.25), ("c", -0.25)]


def test_no_regression_or_zero_k_gives_empty_list():
    comparison = PairedComparison("chrf")
    assert comparison.worst_regressions([("s1", 0.5, 0.75), ("s2", 0.5, 0.5)]) == []
    assert comparison.worst_regressions(ROWS, k=0) == []


def test_row_that_is_not_a_triple_reports_cmp01_and_position():
    comparison = PairedComparison("chrf")
    with pytest.raises(ValueError, match=r"\[CMP-01\] chrf: row 2 "):
        comparison.worst_regressions([("s1", 0.5, 0.25), ("s2", 0.5)])


def test_missing_or_nan_score_reports_cmp02():
    comparison = PairedComparison("chrf")
    with pytest.raises(ValueError, match=r"\[CMP-02\] chrf: row 1 "):
        comparison.worst_regressions([("s1", 0.5, float("nan"))])
    with pytest.raises(ValueError, match=r"\[CMP-02\] chrf: row 2 "):
        comparison.worst_regressions([("s1", 0.5, 0.25), ("s2", None, 0.25)])


def test_score_range_follows_the_comparison_scale():
    bleu = PairedComparison("bleu", scale=100.0)
    assert bleu.worst_regressions([("s1", 63.5, 41.0), ("s2", 20.0, 22.5)]) == [("s1", -22.5)]
    with pytest.raises(ValueError, match=r"\[CMP-03\] chrf: row 1 "):
        PairedComparison("chrf").worst_regressions([("s1", 63.5, 41.0)])


def test_rows_are_checked_even_when_k_is_zero():
    comparison = PairedComparison("chrf")
    with pytest.raises(ValueError, match=r"\[CMP-03\] chrf: row 2 "):
        comparison.worst_regressions([("s1", 0.5, 0.25), ("s2", 1.5, 0.25)], k=0)
