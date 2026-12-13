"""BIO tag sequences and the entity spans they encode."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence

OUTSIDE = "O"


@dataclass(frozen=True, order=True)
class Span:
    """An entity mention over tokens start .. end - 1 (end is exclusive)."""

    start: int
    end: int
    label: str

    def __post_init__(self) -> None:
        if self.end <= self.start:
            raise ValueError("a span must cover at least one token")


@dataclass
class BioReader:
    """Decodes BIO tag sequences into spans and tallies the tags it had to repair."""

    stray_inside: Counter = field(default_factory=Counter)

    def parse_tags(self, tags: Sequence[str]) -> List[Span]:
        """
        Decodes one sentence's BIO tags into entity spans, in order of appearance. A B- tag opens a new span, an I- tag continues the open span when it has the same entity type, and any other tag closes the open span. An I- tag that does not continue an open span of its type is repaired: it opens a new span as if it were a B- tag, and the repair is tallied on the reader per entity type. The tally keeps growing across calls until it is reset. A span still open at the end of the sentence ends there. An empty tag list gives no spans.

        Input-Output Arguments
        :param self: BioReader. The reader that keeps the running tally of repaired tags.
        :param tags: Sequence[str]. One tag per token, such as 'B-PER', 'I-PER' or 'O'.
        :return: List[Span]. The decoded spans, sorted by their first token.
        """
        spans: List[Span] = []
        label, start = None, 0
        for i, tag in enumerate(tags):
            prefix, _, kind = tag.partition("-")
            if prefix == "I" and kind == label:
                continue
            if label is not None:
                spans.append(Span(start, i, label))
                label = None
            if prefix == "I":
                self.stray_inside[kind] += 1
                prefix = "B"
            if prefix == "B":
                label, start = kind, i
        if label is not None:
            spans.append(Span(start, len(tags), label))
        return spans

    def repaired_total(self) -> int:
        """Number of tags repaired since the reader was created or last reset."""
        return sum(self.stray_inside.values())

    def reset(self) -> None:
        """Forget every repair tallied so far."""
        self.stray_inside.clear()


def spans_to_tags(spans: Iterable[Span], length: int) -> List[str]:
    """Encode non-overlapping spans back into a BIO tag list of the given length."""
    tags = [OUTSIDE] * length
    for span in sorted(spans):
        if span.end > length:
            raise ValueError(f"span {span} runs past the sentence end")
        tags[span.start] = f"B-{span.label}"
        for i in range(span.start + 1, span.end):
            tags[i] = f"I-{span.label}"
    return tags
