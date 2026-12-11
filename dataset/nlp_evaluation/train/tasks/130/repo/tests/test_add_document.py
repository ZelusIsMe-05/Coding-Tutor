import pytest

from graderly.counts import MatchCounts
from graderly.spans import Span, SpanScorer


def as_tuple(counts):
    return counts.tp, counts.fp, counts.fn


def test_exact_and_sufficient_overlaps_are_true_positives():
    scorer = SpanScorer()
    gold = [Span(0, 10, "PER"), Span(20, 30, "LOC")]
    predicted = [Span(0, 10, "PER"), Span(20, 26, "LOC")]  # second shares 6 of 10 characters
    assert as_tuple(scorer.add_document(gold, predicted)) == (2, 0, 0)


def test_overlap_below_the_project_minimum_does_not_match():
    scorer = SpanScorer()
    # shares 5 of the 10 gold characters: not enough
    assert as_tuple(scorer.add_document([Span(0, 10, "ORG")], [Span(0, 5, "ORG")])) == (0, 1, 1)


def test_overlap_is_measured_against_the_longer_span():
    scorer = SpanScorer()
    # 6 shared characters out of 10 for both spans, although their union spans 14 characters
    assert as_tuple(scorer.add_document([Span(0, 10, "LOC")], [Span(4, 14, "LOC")])) == (1, 0, 0)


def test_labels_are_compared_in_canonical_form():
    scorer = SpanScorer()
    gold = [Span(0, 6, "PERSON"), Span(10, 16, "GPE"), Span(20, 31, "Organization")]
    predicted = [Span(0, 6, "B-PER"), Span(10, 16, "loc"), Span(20, 31, "I-ORG")]
    assert as_tuple(scorer.add_document(gold, predicted)) == (3, 0, 0)


def test_entity_types_outside_the_benchmark_are_ignored():
    scorer = SpanScorer()
    gold = [Span(0, 4, "DATE"), Span(10, 15, "ORG")]
    predicted = [Span(0, 4, "DATE"), Span(10, 15, "ORG"), Span(20, 25, "MISC")]
    assert as_tuple(scorer.add_document(gold, predicted)) == (1, 0, 0)


def test_each_gold_span_is_matched_at_most_once():
    scorer = SpanScorer()
    gold = [Span(0, 10, "PER"), Span(30, 40, "PER")]
    predicted = [Span(0, 10, "PER"), Span(1, 10, "PER"), Span(50, 60, "PER")]
    assert as_tuple(scorer.add_document(gold, predicted)) == (1, 2, 1)


def test_label_must_agree_for_a_match():
    scorer = SpanScorer()
    assert as_tuple(scorer.add_document([Span(0, 8, "PER")], [Span(0, 8, "ORG")])) == (0, 1, 1)


def test_document_counts_accumulate_into_corpus_totals():
    scorer = SpanScorer(beta=2.0)
    first = scorer.add_document([Span(0, 5, "PER")], [Span(0, 5, "PER"), Span(8, 12, "ORG")])
    second = scorer.add_document([Span(0, 5, "LOC"), Span(9, 14, "ORG")], [Span(0, 5, "LOC")])
    assert first == MatchCounts(tp=1, fp=1, fn=0)
    assert second == MatchCounts(tp=1, fp=0, fn=1)
    assert scorer.totals == MatchCounts(tp=2, fp=1, fn=1)
    assert scorer.f_score == pytest.approx(2 / 3)
