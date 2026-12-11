"""Bigram counts over padded sentences, with add-k smoothed probabilities."""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence

BOS = "<s>"
EOS = "</s>"


class BigramCounts:
    """Counts word bigrams over sentences padded with start and end markers."""

    def __init__(self, k: float = 1.0) -> None:
        self._followers: Dict[str, Counter] = {}
        self._context_totals: Counter = Counter()
        self._seen: Dict[str, None] = {}
        self.k = k

    @property
    def k(self) -> float:
        """The add-k smoothing constant; setting it to zero or less raises ValueError."""
        return self._k

    @k.setter
    def k(self, value: float) -> None:
        if value <= 0:
            raise ValueError("k must be positive")
        self._k = float(value)

    @property
    def vocabulary(self) -> List[str]:
        """Every observed word, lower-cased, in first-seen order, followed by the end marker."""
        return list(self._seen) + [EOS]

    @property
    def sentences(self) -> int:
        """Number of sentences observed so far."""
        return self._context_totals[BOS]

    def observe(self, tokens: Sequence[str]) -> None:
        """Add one tokenized sentence; tokens are lower-cased and padded with BOS and EOS."""
        padded = [BOS] + [token.lower() for token in tokens] + [EOS]
        for token in padded[1:-1]:
            self._seen.setdefault(token, None)
        for prev, word in zip(padded, padded[1:]):
            self._followers.setdefault(prev, Counter())[word] += 1
            self._context_totals[prev] += 1

    def observe_all(self, sentences: Iterable[Sequence[str]]) -> None:
        """Add several tokenized sentences."""
        for tokens in sentences:
            self.observe(tokens)

    def count(self, prev: Optional[str], word: str) -> int:
        """Raw number of times word followed prev; prev=None means the start of a sentence."""
        context = BOS if prev is None else prev.lower()
        return self._followers.get(context, Counter())[word.lower()]

    def prob(self, prev: Optional[str], word: str) -> float:
        """Add-k smoothed P(word | prev); prev=None scores the first word of a sentence.

        Both words are lower-cased. The k pseudo-counts are spread over the whole
        vocabulary (observed words plus the end marker), so unseen pairs get a
        small non-zero probability and unknown contexts a uniform one.
        """
        context = BOS if prev is None else prev.lower()
        size = len(self._seen) + 1
        return (self.count(prev, word) + self._k) / (self._context_totals[context] + self._k * size)
