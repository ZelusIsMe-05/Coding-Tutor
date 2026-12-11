import pytest

from concordia.agreement import SpanPair, match_annotators
from concordia.spans import Span


def test_aliases_and_chunk_prefixes_are_resolved_before_comparing():
    first = [Span.from_standoff("d1", "T1\tPER 0 4\tAnna"), Span("d1", 10, 16, "gpe")]
    second = [Span("d1", 0, 4, "B-PERSON"), Span("d1", 10, 16, "LOC")]
    report = match_annotators(first, second)
    assert report.pairs == [SpanPair(first[0], second[0], 1.0), SpanPair(first[1], second[1], 1.0)]
    assert report.only_first == []
    assert report.only_second == []


def test_overlap_uses_the_project_measure_and_threshold():
    first = [Span("d1", 0, 10, "ORG"), Span("d2", 0, 10, "ORG"), Span("d3", 0, 12, "ORG"), Span("d4", 0, 20, "ORG")]
    second = [Span("d1", 4, 10, "ORG"), Span("d2", 6, 10, "ORG"), Span("d3", 6, 14, "ORG"), Span("d4", 5, 9, "ORG")]
    report = match_annotators(first, second)
    assert report.pairs == [SpanPair(first[0], second[0], 0.75), SpanPair(first[2], second[2], 0.6)]
    assert report.only_first == [first[1], first[3]]
    assert report.only_second == [second[1], second[3]]


def test_largest_overlap_is_paired_first():
    a1 = Span("d1", 0, 10, "PERSON")
    a2 = Span("d1", 2, 12, "PERSON")
    b1 = Span("d1", 2, 11, "PERSON")
    report = match_annotators([a1, a2], [b1])
    assert [(pair.first, pair.second) for pair in report.pairs] == [(a2, b1)]
    assert report.pairs[0].overlap == pytest.approx(18 / 19)
    assert report.only_first == [a1]
    assert report.only_second == []


def test_doubt_and_note_spans_are_left_out():
    first = [Span("d1", 0, 5, "LOC"), Span("d1", 20, 30, "unsure")]
    second = [Span("d1", 0, 5, "Location"), Span("d1", 40, 44, "I-NOTE")]
    report = match_annotators(first, second)
    assert report.pairs == [SpanPair(first[0], second[0], 1.0)]
    assert report.only_first == []
    assert report.only_second == []
    assert report.f1 == 1.0


def test_unlabelled_matching_ignores_tags():
    first = [Span("d1", 0, 8, "PER")]
    second = [Span("d1", 0, 8, "ORG")]
    strict = match_annotators(first, second)
    assert strict.pairs == []
    assert strict.only_first == first
    assert strict.only_second == second
    loose = match_annotators(first, second, labelled=False)
    assert loose.pairs == [SpanPair(first[0], second[0], 1.0)]


def test_spans_of_different_documents_never_pair():
    first = [Span("a", 0, 5, "LOC")]
    second = [Span("b", 0, 5, "LOC")]
    report = match_annotators(first, second)
    assert report.pairs == []
    assert report.only_first == first
    assert report.only_second == second


def test_results_are_listed_in_document_order():
    first = [Span("d2", 0, 4, "PER"), Span("d1", 30, 35, "ORG"), Span("d1", 5, 9, "PER")]
    second = [Span("d1", 50, 52, "LOC"), Span("d2", 0, 4, "PER"), Span("d1", 5, 9, "PER")]
    report = match_annotators(iter(first), iter(second))
    assert [(pair.first, pair.second) for pair in report.pairs] == [
        (Span("d1", 5, 9, "PER"), Span("d1", 5, 9, "PER")),
        (Span("d2", 0, 4, "PER"), Span("d2", 0, 4, "PER")),
    ]
    assert report.only_first == [Span("d1", 30, 35, "ORG")]
    assert report.only_second == [Span("d1", 50, 52, "LOC")]


def test_equal_overlaps_go_to_the_earlier_first_span():
    early = Span("d1", 0, 10, "PER")
    late = Span("d1", 4, 14, "PER")
    other = Span("d1", 2, 12, "PER")
    report = match_annotators([late, early], [other])
    assert report.pairs == [SpanPair(early, other, 0.8)]
    assert report.only_first == [late]
