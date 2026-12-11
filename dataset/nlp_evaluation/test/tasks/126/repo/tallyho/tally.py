"""Span-level tallies of matched mentions that add up across sentences."""

from collections import Counter
from typing import Iterable, Tuple

from tallyho.normalize import canonical_mention

Mention = Tuple[str, str]


class SpanTally:
    """True-positive, false-positive and false-negative mention counts."""

    UNSCORED_LABELS = frozenset({"MISC", "O"})

    def __init__(self, tp: int = 0, fp: int = 0, fn: int = 0) -> None:
        if min(tp, fp, fn) < 0:
            raise ValueError("counts must not be negative")
        self.tp, self.fp, self.fn = tp, fp, fn

    def __add__(self, other: "SpanTally") -> "SpanTally":
        if not isinstance(other, SpanTally):
            return NotImplemented
        return SpanTally(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    def __radd__(self, other: object) -> "SpanTally":
        return self if other == 0 else NotImplemented  # lets sum() start from 0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpanTally):
            return NotImplemented
        return (self.tp, self.fp, self.fn) == (other.tp, other.fp, other.fn)

    def __lt__(self, other: "SpanTally") -> bool:
        """Order tallies by F1, so that max() picks the best system."""
        if not isinstance(other, SpanTally):
            return NotImplemented
        return self.f1 < other.f1

    def __repr__(self) -> str:
        return f"SpanTally(tp={self.tp}, fp={self.fp}, fn={self.fn})"

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall; 0.0 when nothing matched."""
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 0.0

    @classmethod
    def from_sentence(cls, gold: Iterable[Mention], predicted: Iterable[Mention]) -> "SpanTally":
        """
        Counts how well the predicted mentions of one sentence match its gold mentions. Each mention is a (label, text) pair. Labels are compared without regard to case, and texts are compared in the project's canonical mention form, so superficial differences in spelling or punctuation are not errors. Mentions whose label the tally class leaves out of scoring are ignored on both sides, and so are mentions whose text is empty once canonicalized. Matching treats each side as a multiset: a mention given twice must be predicted twice to count twice. Unmatched predictions are false positives and unmatched gold mentions are false negatives; empty inputs give an all-zero tally.

        Input-Output Arguments
        :param cls: SpanTally. The tally class, which knows which labels are left out of scoring.
        :param gold: Iterable[Mention]. The reference (label, text) mentions of the sentence.
        :param predicted: Iterable[Mention]. The system's (label, text) mentions of the sentence.
        :return: SpanTally. The true-positive, false-positive and false-negative counts of the sentence.
        """
        def keyed(mentions):
            keys = Counter()
            for label, text in mentions:
                label = label.upper()
                if label in cls.UNSCORED_LABELS:
                    continue
                canonical = canonical_mention(text)
                if canonical:
                    keys[(label, canonical)] += 1
            return keys

        gold_keys, predicted_keys = keyed(gold), keyed(predicted)
        tp = sum((gold_keys & predicted_keys).values())
        return cls(tp=tp, fp=sum(predicted_keys.values()) - tp, fn=sum(gold_keys.values()) - tp)


def corpus_tally(pairs: Iterable[Tuple[Iterable[Mention], Iterable[Mention]]]) -> SpanTally:
    """Add up the sentence tallies of (gold, predicted) mention lists."""
    return sum((SpanTally.from_sentence(gold, predicted) for gold, predicted in pairs), SpanTally())
