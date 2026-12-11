import pytest

from galley.proof import LineAligner


def test_matching_lines_are_left_out_and_trailing_space_is_ignored():
    aligner = LineAligner()
    assert aligner.line_report(["The cat", "sat on  "], ["The cat", "sat on"]) == []


def test_substitution_and_extra_character_are_encoded_per_run():
    aligner = LineAligner()
    report = aligner.line_report(["Proof", "c0lour"], ["Proof", "color"])
    assert report == [(2, "1=1X2=1I1=")]


def test_missing_lines_on_either_side_are_compared_with_an_empty_line():
    aligner = LineAligner()
    assert aligner.line_report(["abc", "de", "xy"], ["abc", "de"]) == [(3, "2I")]
    assert aligner.line_report(["abc"], ["abc", "end"]) == [(2, "3D")]


def test_numbering_starts_at_first_line():
    aligner = LineAligner()
    assert aligner.line_report(["one", "twu"], ["one", "two"], first_line=10) == [(11, "2=1X")]


def test_swapped_letters_are_aligned_as_two_mismatches():
    aligner = LineAligner()
    assert aligner.line_report(["ab"], ["ba"]) == [(1, "2X")]


def test_case_handling_follows_the_aligner():
    page = ["HELLO wrld", "Same Line"]
    proof = ["hello world", "same line"]
    assert LineAligner(ignore_case=True).line_report(page, proof) == [(1, "7=1D3=")]
    assert LineAligner().line_report(page[1:], proof[1:]) == [(1, "1X4=1X3=")]


def test_negative_first_line_is_rejected():
    with pytest.raises(ValueError):
        LineAligner().line_report(["a"], ["b"], first_line=-1)
