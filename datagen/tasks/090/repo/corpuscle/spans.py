"""The Span record shared by readers, writers and agreement scoring."""

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Span:
    """A labelled character range [start, end) of a document, with its annotation id.
    Fields, in order: start, end, label, ident (default ''). Spans sort by position."""

    start: int
    end: int
    label: str
    ident: str = ""

    @property
    def length(self) -> int:
        """Number of characters covered by the span."""
        return self.end - self.start

    def overlaps(self, other: "Span") -> bool:
        """True when the two spans share at least one character."""
        return self.start < other.end and other.start < self.end
