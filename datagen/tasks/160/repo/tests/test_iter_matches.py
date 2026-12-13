from alignist.matching import iter_matches
from alignist.spans import Span, SpanMatch


def test_overlapping_spans_are_paired_best_first():
    gold = [Span(0, 1, "PER"), Span(4, 4, "LOC")]
    predicted = [Span(4, 4, "LOC"), Span(0, 1, "PER")]
    assert list(iter_matches(gold, predicted)) == [
        SpanMatch(gold[0], predicted[1], 2),
        SpanMatch(gold[1], predicted[0], 1),
    ]


def test_single_shared_token_is_enough_whatever_the_labels():
    assert list(iter_matches([Span(3, 3, "ORG")], [Span(3, 5, "ORG")])) == [
        SpanMatch(Span(3, 3, "ORG"), Span(3, 5, "ORG"), 1)
    ]
    assert list(iter_matches([Span(0, 1, "PER")], [Span(1, 2, "ORG")])) == [
        SpanMatch(Span(0, 1, "PER"), Span(1, 2, "ORG"), 1)
    ]


def test_matching_label_wins_an_overlap_tie():
    gold = [Span(0, 2, "PER")]
    predicted = [Span(0, 2, "ORG"), Span(0, 2, "PER")]
    assert list(iter_matches(gold, predicted)) == [SpanMatch(gold[0], predicted[1], 3)]


def test_shorter_prediction_wins_the_next_tie():
    gold = [Span(2, 3, "LOC")]
    predicted = [Span(0, 3, "LOC"), Span(2, 4, "LOC")]
    assert list(iter_matches(gold, predicted)) == [SpanMatch(gold[0], predicted[1], 2)]


def test_acceptance_order_and_fields():
    gold = [Span(0, 3, "PER"), Span(5, 6, "LOC")]
    predicted = [Span(2, 5, "PER"), Span(5, 6, "LOC")]
    summary = [(m.gold.start, m.predicted.start, m.shared) for m in iter_matches(gold, predicted)]
    assert summary == [(5, 5, 2), (0, 2, 2)]


def test_duplicate_spans_are_matched_by_position():
    span = Span(1, 2, "PER")
    assert list(iter_matches([span, span], [span, span])) == [
        SpanMatch(span, span, 2),
        SpanMatch(span, span, 2),
    ]


def test_empty_or_disjoint_inputs_yield_nothing():
    assert list(iter_matches([], [Span(0, 0, "PER")])) == []
    assert list(iter_matches([Span(0, 1, "PER")], [])) == []
    assert list(iter_matches([Span(0, 1, "PER")], [Span(2, 4, "PER")])) == []


def test_matches_are_produced_lazily():
    gold = [Span(0, 1, "PER"), Span(4, 4, "LOC")]
    predicted = [Span(4, 4, "LOC"), Span(0, 1, "PER")]
    stream = iter_matches(gold, predicted)
    assert next(stream) == SpanMatch(gold[0], predicted[1], 2)
    assert next(stream).shared == 1
