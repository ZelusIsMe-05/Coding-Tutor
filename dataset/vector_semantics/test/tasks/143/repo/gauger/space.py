"""Sparse word vectors built from co-occurrence counts, with lookup statistics."""

import math
from collections import Counter
from typing import Dict, List, Mapping, Tuple

Vector = Dict[str, float]


class OutOfVocabulary(KeyError):
    """Raised when a word has no vector in the space."""


class WordSpace:
    """Sparse word vectors that keep statistics on which words get looked up.

    While ``recording`` is true, every successful vector lookup is counted in ``usage``
    and every lookup of an unknown word is counted in ``misses``.
    """

    def __init__(self, vectors: Mapping[str, Mapping[str, float]]) -> None:
        self._vectors: Dict[str, Vector] = {
            word: {context: float(x) for context, x in row.items() if x} for word, row in vectors.items()
        }
        self._norms = {word: math.sqrt(sum(x * x for x in row.values())) for word, row in self._vectors.items()}
        self.usage: Counter = Counter()
        self.misses: Counter = Counter()
        self.recording = True

    @classmethod
    def from_counts(cls, counts: Mapping[str, Mapping[str, int]]) -> "WordSpace":
        """Build a space whose vectors hold the positive PMI of every word-context count."""
        total = sum(sum(row.values()) for row in counts.values())
        context_totals: Counter = Counter()
        for row in counts.values():
            context_totals.update(row)
        vectors = {}
        for word, row in counts.items():
            word_total = sum(row.values())
            vectors[word] = {
                context: max(0.0, math.log(n * total / (word_total * context_totals[context])))
                for context, n in row.items() if n > 0
            }
        return cls(vectors)

    def __contains__(self, word: str) -> bool:
        return word in self._vectors

    def __len__(self) -> int:
        return len(self._vectors)

    def vector(self, word: str) -> Vector:
        """Return a copy of the word's vector, counting the lookup; raise OutOfVocabulary if it has none."""
        if word not in self._vectors:
            if self.recording:
                self.misses[word] += 1
            raise OutOfVocabulary(word)
        if self.recording:
            self.usage[word] += 1
        return dict(self._vectors[word])

    def cosine(self, left: str, right: str) -> float:
        """Cosine similarity of two words' vectors, 0.0 if either is all zeros; both lookups are counted."""
        u, v = self.vector(left), self.vector(right)
        norm = self._norms[left] * self._norms[right]
        if norm == 0:
            return 0.0
        if len(u) > len(v):
            u, v = v, u
        return sum(x * v.get(context, 0.0) for context, x in u.items()) / norm

    def most_similar(self, word: str, k: int = 5) -> List[Tuple[str, float]]:
        """The k other words closest to `word` by cosine, most similar first, ties in alphabetical order."""
        scored = [(other, self.cosine(word, other)) for other in self._vectors if other != word]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]
