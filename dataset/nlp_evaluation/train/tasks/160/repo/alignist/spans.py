"""Span types and span arithmetic for entity-level evaluation."""

from typing import Iterator, List, NamedTuple, Optional, Sequence


class Span(NamedTuple):
    """A labelled entity span over token positions; `start` and `end` are both inclusive."""

    start: int
    end: int
    label: str

    @property
    def length(self) -> int:
        """Number of tokens the span covers."""
        return self.end - self.start + 1


class SpanMatch(NamedTuple):
    """A gold span, the predicted span matched to it, and the number of tokens they share."""

    gold: Span
    predicted: Span
    shared: int


def token_overlap(a: Span, b: Span) -> int:
    """Number of token positions covered by both spans (ends are inclusive); 0 if they are disjoint."""
    return max(0, min(a.end, b.end) - max(a.start, b.start) + 1)


def _iter_bio_spans(tags: Sequence[str]) -> Iterator[Span]:
    start: Optional[int] = None
    label = ""
    for i, tag in enumerate(list(tags) + ["O"]):
        prefix, _, kind = tag.partition("-")
        if start is not None and (prefix != "I" or kind != label):
            yield Span(start, i - 1, label)
            start = None
        if prefix == "B" or (prefix == "I" and start is None):
            start, label = i, kind


def spans_from_bio(tags: Sequence[str]) -> List[Span]:
    """Collect the spans of a BIO tag sequence; a stray I- tag starts a new span."""
    return list(_iter_bio_spans(tags))
