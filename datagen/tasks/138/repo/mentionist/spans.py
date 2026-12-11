"""Entity spans, BIO conversion and overlap resolution for merged NER output."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True, eq=False)
class Span:
    """A labelled token range ``[start, end)`` with a confidence score."""

    start: int
    end: int
    label: str
    score: float = 1.0

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span bounds {self.start}..{self.end}")

    def __len__(self) -> int:
        return self.end - self.start

    def __eq__(self, other: object) -> bool:
        """Two spans are the same mention when bounds and label match; scores are ignored."""
        if not isinstance(other, Span):
            return NotImplemented
        return (self.start, self.end, self.label) == (other.start, other.end, other.label)

    def __hash__(self) -> int:
        return hash((self.start, self.end, self.label))

    def __lt__(self, other: "Span") -> bool:
        """Text order: earlier start first, then the longer span, then the label."""
        return (self.start, -self.end, self.label) < (other.start, -other.end, other.label)

    def __add__(self, other: "Span") -> "Span":
        """Pool two votes for the same mention into one span whose score is their sum."""
        if self != other:
            raise ValueError("only proposals for the same mention can be added")
        return Span(self.start, self.end, self.label, self.score + other.score)


def spans_from_bio(tags: Sequence[str], score: float = 1.0) -> List[Span]:
    """Convert a BIO tag sequence to spans; a stray I- tag opens a new span."""
    spans: List[Span] = []
    start, label = 0, None
    for i, tag in enumerate([*tags, "O"]):
        prefix, _, kind = tag.partition("-")
        if prefix == "I" and kind == label:
            continue
        if label is not None:
            spans.append(Span(start, i, label, score))
            label = None
        if prefix in ("B", "I"):
            start, label = i, kind
    return spans


def spans_to_bio(spans: Iterable[Span], length: int) -> List[str]:
    """Render non-overlapping spans as a BIO tag sequence of the given length."""
    tags = ["O"] * length
    for span in spans:
        tags[span.start] = f"B-{span.label}"
        for i in range(span.start + 1, span.end):
            tags[i] = f"I-{span.label}"
    return tags


class SpanResolver:
    """Merges the mentions proposed by several taggers into one non-overlapping set."""

    def __init__(self, label_priority: Sequence[str] = ()) -> None:
        self._rank: Dict[str, int] = {label: i for i, label in enumerate(label_priority)}

    def _precedence(self, span: Span) -> Tuple[int, int, float, int, str]:
        """Sort key for competing spans: labels from the priority list first, in listed order,
        then longer spans, then higher (pooled) scores, then earlier starts, then by label."""
        rank = self._rank.get(span.label, len(self._rank))
        return (rank, -len(span), -span.score, span.start, span.label)

    def resolve(self, spans: Iterable[Span]) -> List[Span]:
        """
        Combines the mentions proposed by several taggers into one set of non-overlapping mentions. Proposals that cover the same tokens with the same label are first pooled into a single mention by adding the spans together, so agreeing taggers strengthen each other. The pooled mentions then compete in the resolver's precedence order: a mention is kept unless it overlaps a mention kept before it. Mentions that only touch (one ends where the next starts) do not overlap. An empty input gives an empty list.

        Input-Output Arguments
        :param self: SpanResolver. The resolver, which holds the label priority used to decide between competing mentions.
        :param spans: Iterable[Span]. The proposals of all taggers, in any order, possibly with duplicates.
        :return: List[Span]. The kept mentions, with pooled scores, in text order.
        """
        pooled = []
        for span in spans:
            for i, seen in enumerate(pooled):
                if seen == span:
                    pooled[i] = seen + span
                    break
            else:
                pooled.append(span)
        chosen = []
        for candidate in sorted(pooled, key=self._precedence):
            if all(candidate.end <= kept.start or kept.end <= candidate.start for kept in chosen):
                chosen.append(candidate)
        return sorted(chosen)

    def resolve_bio(self, taggings: Sequence[Sequence[str]]) -> List[str]:
        """Resolve several BIO taggings of the same sentence into a single tagging."""
        if not taggings:
            return []
        length = len(taggings[0])
        if any(len(tags) != length for tags in taggings):
            raise ValueError("all taggings must cover the same tokens")
        proposals = [span for tags in taggings for span in spans_from_bio(tags)]
        return spans_to_bio(self.resolve(proposals), length)

    def coverage(self, spans: Iterable[Span], length: int) -> float:
        """Share of the sentence's tokens covered by the resolved mentions."""
        if length <= 0:
            raise ValueError("length must be positive")
        return sum(len(span) for span in self.resolve(spans)) / length
