"""Labelled character spans and the operators the corpus code relies on."""

from functools import total_ordering
from typing import Tuple


@total_ordering
class Span:
    """A labelled, half-open character range [start, end) of a document text.

    Spans are equal when start, end and label all match, and they are hashable. They sort
    by start, then longer spans first, then label. ``a + b`` returns the smallest span that
    covers both operands, gaps included; the labels must match, otherwise ValueError.
    """

    __slots__ = ("start", "end", "label")

    def __init__(self, start: int, end: int, label: str) -> None:
        if start < 0 or end <= start:
            raise ValueError(f"invalid span offsets [{start}, {end})")
        self.start = start
        self.end = end
        self.label = label

    def _key(self) -> Tuple[int, int, str]:
        return (self.start, -self.end, self.label)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Span):
            return NotImplemented
        return (self.start, self.end, self.label) == (other.start, other.end, other.label)

    def __hash__(self) -> int:
        return hash((self.start, self.end, self.label))

    def __lt__(self, other: "Span") -> bool:
        if not isinstance(other, Span):
            return NotImplemented
        return self._key() < other._key()

    def __add__(self, other: "Span") -> "Span":
        if not isinstance(other, Span):
            return NotImplemented
        if other.label != self.label:
            raise ValueError(f"cannot join a {self.label!r} span with a {other.label!r} span")
        return Span(min(self.start, other.start), max(self.end, other.end), self.label)

    def __len__(self) -> int:
        return self.end - self.start

    def __repr__(self) -> str:
        return f"Span({self.start}, {self.end}, {self.label!r})"

    def overlaps(self, other: "Span") -> bool:
        """True if the two ranges share at least one character."""
        return self.start < other.end and other.start < self.end
