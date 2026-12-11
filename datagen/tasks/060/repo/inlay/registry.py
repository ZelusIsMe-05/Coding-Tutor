"""Corpus-wide registry of annotated spans."""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Span:
    """One annotated stretch of a document's plain text (end offset exclusive)."""

    span_id: str
    doc_id: str
    label: str
    start: int
    end: int
    text: str


class SpanRegistry:
    """Hands out corpus-wide span ids and keeps every registered span."""

    def __init__(self, prefix: str = "T") -> None:
        self.prefix = prefix
        self._next_number = 1
        self.spans: Dict[str, Span] = {}
        self.label_counts: Counter = Counter()

    def register(self, doc_id: str, label: str, start: int, end: int, text: str) -> Span:
        """Create, store and return a span with the next id (prefix plus a running number that
        continues across documents); the label is upper-cased and counted in label_counts."""
        span = Span(f"{self.prefix}{self._next_number}", doc_id, label.upper(), start, end, text)
        self._next_number += 1
        self.spans[span.span_id] = span
        self.label_counts[span.label] += 1
        return span

    def in_document(self, doc_id: str) -> List[Span]:
        """Spans of one document, in registration order."""
        return [span for span in self.spans.values() if span.doc_id == doc_id]

    def __len__(self) -> int:
        return len(self.spans)
