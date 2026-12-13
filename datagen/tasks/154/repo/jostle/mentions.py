"""Flatten overlapping entity candidates from several taggers into one layer."""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Mention:
    """A candidate entity over tokens [start, end) with its tagger confidence."""

    start: int
    end: int
    label: str
    score: float


def _precedence(mention: Mention) -> Tuple[float, int, int, str]:
    """Sort key for settling overlaps: higher score, then longer span, then earlier start, then label."""
    return (-mention.score, -(mention.end - mention.start), mention.start, mention.label)


class CandidatePool:
    """Collects entity candidates for one sentence and picks a consistent subset."""

    def __init__(self, threshold: float = 0.5) -> None:
        self._candidates: List[Mention] = []
        self.threshold = threshold

    @property
    def threshold(self) -> float:
        """Minimum score a candidate needs to take part; must lie in [0, 1]."""
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"threshold must lie in [0, 1], got {value}")
        self._threshold = value

    @property
    def active(self) -> List[Mention]:
        """Candidates whose score reaches the current threshold, in insertion order."""
        return [m for m in self._candidates if m.score >= self._threshold]

    def add(self, start: int, end: int, label: str, score: float) -> Mention:
        """Register a candidate span; end is exclusive and must exceed start."""
        if start < 0 or end <= start:
            raise ValueError(f"invalid span [{start}, {end})")
        mention = Mention(start, end, label, score)
        self._candidates.append(mention)
        return mention

    def flatten(self) -> List[Mention]:
        """
        Chooses a consistent set of entity mentions from the candidates. Only candidates whose score reaches the pool's current threshold take part, so changing the threshold changes later results. Overlaps are settled greedily in the pool's precedence order for competing candidates: a candidate is kept only if none of its tokens is covered by a candidate kept before it. The kept mentions are returned ordered by start token; the result is empty when no candidate takes part.

        Input-Output Arguments
        :param self: CandidatePool. The pool holding the candidates and the score threshold.
        :return: List[Mention]. The non-overlapping mentions, ordered by start token.
        """
        kept = []
        covered = set()
        for mention in sorted(self.active, key=_precedence):
            tokens = range(mention.start, mention.end)
            if any(i in covered for i in tokens):
                continue
            kept.append(mention)
            covered.update(tokens)
        kept.sort(key=lambda m: m.start)
        return kept

    def to_bio(self, n_tokens: int) -> List[str]:
        """BIO tags for a sentence of n_tokens built from the flattened mentions."""
        tags = ["O"] * n_tokens
        for mention in self.flatten():
            tags[mention.start] = f"B-{mention.label}"
            for i in range(mention.start + 1, min(mention.end, n_tokens)):
                tags[i] = f"I-{mention.label}"
        return tags
