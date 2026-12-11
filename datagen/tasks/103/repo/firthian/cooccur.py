"""Windowed co-occurrence counting and positive PMI weighting."""

import math
from collections import Counter
from typing import Dict, List, Sequence


class CooccurrenceCounts:
    """Symmetric word-context counts collected within a fixed window around each token."""

    def __init__(self, window: int = 2) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        self.window = window
        self._pairs: Counter = Counter()
        self._rows: Counter = Counter()
        self._cols: Counter = Counter()

    def update(self, tokens: Sequence[str]) -> None:
        """Count every (word, context) pair whose positions are at most `window` apart."""
        for i, word in enumerate(tokens):
            lo, hi = max(0, i - self.window), min(len(tokens), i + self.window + 1)
            for j in range(lo, hi):
                if j != i:
                    self._pairs[word, tokens[j]] += 1
                    self._rows[word] += 1
                    self._cols[tokens[j]] += 1

    @property
    def vocabulary(self) -> List[str]:
        """Every word seen as a target, sorted alphabetically."""
        return sorted(self._rows)

    @property
    def total(self) -> int:
        """Total number of counted pairs."""
        return sum(self._rows.values())

    def count(self, word: str, context: str) -> int:
        """How often context appeared in the window of word."""
        return self._pairs[word, context]

    def pmi(self, word: str, context: str) -> float:
        """Pointwise mutual information in nats; -inf for pairs never seen together."""
        joint = self._pairs[word, context]
        if joint == 0:
            return float("-inf")
        return math.log(joint * self.total / (self._rows[word] * self._cols[context]))


def ppmi_rows(counts: CooccurrenceCounts) -> Dict[str, List[float]]:
    """Positive PMI vector of every vocabulary word, columns in vocabulary order."""
    vocab = counts.vocabulary
    return {word: [max(0.0, counts.pmi(word, ctx)) for ctx in vocab] for word in vocab}
