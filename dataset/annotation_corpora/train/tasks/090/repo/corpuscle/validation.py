"""Validation of span annotations against their document text and tag set."""

from typing import Collection, List, Sequence, Tuple

from corpuscle.spans import Span


class AnnotationError(Exception):
    """One invalid annotation. `code` is the stable identifier shown to annotators."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def check_span(text: str, start: int, end: int, label: str, covered: str,
               tagset: Collection[str]) -> None:
    """Raise AnnotationError unless the span is valid. Checks run in this order and the
    first failure wins: S01 offsets outside the text or start >= end, S02 label not in
    the tag set, S03 covered text differs from text[start:end], S04 span begins or ends
    with whitespace."""
    if not 0 <= start < end <= len(text):
        raise AnnotationError("S01", f"offsets {start}-{end} do not fit a text of length {len(text)}")
    if label not in tagset:
        raise AnnotationError("S02", f"label {label!r} is not in the tag set")
    if text[start:end] != covered:
        raise AnnotationError("S03", f"covered text {covered!r} differs from {text[start:end]!r}")
    if text[start].isspace() or text[end - 1].isspace():
        raise AnnotationError("S04", "span begins or ends with whitespace")


def crossing_pairs(spans: Sequence[Span]) -> List[Tuple[Span, Span]]:
    """Return the pairs of spans that overlap without one containing the other."""
    ordered = sorted(spans)
    pairs = []
    for i, left in enumerate(ordered):
        for right in ordered[i + 1:]:
            if right.start >= left.end:
                break
            if right.end > left.end and right.start > left.start:
                pairs.append((left, right))
    return pairs
