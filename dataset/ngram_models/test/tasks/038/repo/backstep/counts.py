"""Counting n-grams of every order up to a maximum, from tokenized sentences."""

from collections import Counter
from typing import Iterable, List, Sequence


class NgramCounts:
    """Counts of all n-grams of length 1..order seen in a corpus of tokenized sentences."""

    def __init__(self, order: int = 3) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self._table: Counter = Counter()
        self._tokens = 0

    @classmethod
    def from_sentences(cls, sentences: Iterable[Sequence[str]], order: int = 3) -> "NgramCounts":
        """Build counts from an iterable of tokenized sentences."""
        counts = cls(order)
        for sentence in sentences:
            counts.add_sentence(sentence)
        return counts

    def add_sentence(self, words: Sequence[str]) -> None:
        """Count every n-gram of length 1..order inside one sentence (no padding, nothing across sentences)."""
        tokens = tuple(words)
        self._tokens += len(tokens)
        for n in range(1, self.order + 1):
            for i in range(len(tokens) - n + 1):
                self._table[tokens[i:i + n]] += 1

    def count(self, ngram: Sequence[str]) -> int:
        """How often the n-gram occurred; the empty n-gram counts every token of the corpus."""
        if not ngram:
            return self._tokens
        return self._table[tuple(ngram)]

    def vocabulary(self) -> List[str]:
        """Distinct words seen in the corpus, sorted."""
        return sorted(ngram[0] for ngram in self._table if len(ngram) == 1)

    def __len__(self) -> int:
        return len(self._table)
