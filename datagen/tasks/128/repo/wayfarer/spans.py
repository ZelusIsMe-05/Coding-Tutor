"""Conversion between BIO tag sequences and labelled spans."""

from typing import List, Sequence, Tuple

Span = Tuple[str, int, int]


def bio_spans(tags: Sequence[str]) -> List[Span]:
    """(label, start, end) spans of a BIO tag sequence, end exclusive.

    An I- tag that does not continue a span of the same label opens a new span.
    """
    spans: List[Span] = []
    label, start = None, 0
    for i, tag in enumerate(tags):
        prefix, _, kind = tag.partition("-")
        if prefix == "B" or (prefix == "I" and kind != label):
            if label is not None:
                spans.append((label, start, i))
            label, start = kind, i
        elif prefix != "I":
            if label is not None:
                spans.append((label, start, i))
            label = None
    if label is not None:
        spans.append((label, start, len(tags)))
    return spans


def spans_to_bio(length: int, spans: Sequence[Span]) -> List[str]:
    """BIO tags for a sentence of the given length; spans must not overlap."""
    tags = ["O"] * length
    for label, start, end in spans:
        if not 0 <= start < end <= length:
            raise ValueError(f"span {(label, start, end)} is outside the sentence")
        if any(tag != "O" for tag in tags[start:end]):
            raise ValueError(f"span {(label, start, end)} overlaps another span")
        tags[start] = f"B-{label}"
        for i in range(start + 1, end):
            tags[i] = f"I-{label}"
    return tags
