import pytest

from mentionist.spans import Span, SpanResolver


def test_priority_labels_win_over_higher_scores():
    resolver = SpanResolver(label_priority=["PER", "ORG"])
    proposals = [
        Span(0, 2, "ORG", 0.9),
        Span(1, 2, "PER", 0.4),
        Span(3, 5, "ORG", 0.6),
        Span(4, 6, "LOC", 0.99),
    ]
    assert resolver.resolve(proposals) == [Span(1, 2, "PER"), Span(3, 5, "ORG")]


def test_longer_mentions_win_when_labels_rank_equally():
    resolver = SpanResolver()
    proposals = [Span(1, 2, "LOC", 0.95), Span(0, 3, "GPE", 0.5)]
    assert resolver.resolve(proposals) == [Span(0, 3, "GPE")]


def test_agreeing_proposals_pool_their_scores():
    resolver = SpanResolver()
    proposals = [Span(1, 3, "ORG", 0.7), Span(0, 2, "ORG", 0.4), Span(0, 2, "ORG", 0.4)]
    result = resolver.resolve(proposals)
    assert result == [Span(0, 2, "ORG")]
    assert result[0].score == pytest.approx(0.8)


def test_touching_mentions_are_all_kept_in_text_order():
    resolver = SpanResolver()
    proposals = [Span(3, 5, "PER"), Span(0, 3, "ORG"), Span(5, 6, "LOC")]
    assert resolver.resolve(proposals) == [Span(0, 3, "ORG"), Span(3, 5, "PER"), Span(5, 6, "LOC")]


def test_full_tie_prefers_the_earlier_mention():
    resolver = SpanResolver()
    proposals = [Span(1, 3, "LOC", 0.5), Span(0, 2, "LOC", 0.5)]
    assert resolver.resolve(proposals) == [Span(0, 2, "LOC")]


def test_bio_taggings_are_resolved_with_the_same_precedence():
    resolver = SpanResolver()
    taggings = [
        ["B-PER", "I-PER", "O", "B-LOC"],
        ["B-PER", "I-PER", "O", "O"],
        ["O", "B-ORG", "I-ORG", "I-ORG"],
    ]
    assert resolver.resolve_bio(taggings) == ["O", "B-ORG", "I-ORG", "I-ORG"]


def test_empty_input_gives_empty_list():
    assert SpanResolver(["PER"]).resolve([]) == []
