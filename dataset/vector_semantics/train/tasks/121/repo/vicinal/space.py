"""Sparse symmetric co-occurrence storage with PPMI and cosine lookups."""

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple


class CooccurrenceTable:
    """Sparse word-by-context table of accumulated co-occurrence weights."""

    def __init__(self) -> None:
        self._cells: Dict[str, Dict[str, float]] = defaultdict(dict)

    def bump(self, word: str, context: str, amount: float = 1.0) -> None:
        """Add `amount` to the (word, context) cell and to its mirror (context, word).

        One call records the pair in both directions; a word paired with itself only
        touches its diagonal cell once.
        """
        row = self._cells[word]
        row[context] = row.get(context, 0.0) + amount
        if context != word:
            mirror = self._cells[context]
            mirror[word] = mirror.get(word, 0.0) + amount

    def weight(self, word: str, context: str) -> float:
        """Accumulated weight of the (word, context) cell, 0.0 when never seen."""
        return self._cells.get(word, {}).get(context, 0.0)

    def row(self, word: str) -> Dict[str, float]:
        """A copy of the non-empty cells in the word's row."""
        return dict(self._cells.get(word, {}))

    def vocabulary(self) -> List[str]:
        """Every word that has at least one cell, sorted."""
        return sorted(self._cells)

    def total(self) -> float:
        """Sum of all cells."""
        return sum(sum(row.values()) for row in self._cells.values())

    def prune(self, words: Iterable[str]) -> None:
        """Remove the given words both as rows and as contexts."""
        drop = set(words)
        for word in drop:
            self._cells.pop(word, None)
        for row in self._cells.values():
            for word in drop & row.keys():
                del row[word]

    def ppmi(self, word: str, context: str) -> float:
        """Positive pointwise mutual information of one cell (0.0 for an empty cell)."""
        cell = self.weight(word, context)
        if cell == 0.0:
            return 0.0
        total = self.total()
        p_word = sum(self._cells[word].values()) / total
        p_context = sum(self._cells[context].values()) / total
        return max(0.0, math.log2((cell / total) / (p_word * p_context)))

    def cosine(self, first: str, second: str) -> float:
        """Cosine similarity of two rows; 0.0 if either row is empty."""
        a, b = self.row(first), self.row(second)
        dot = sum(value * b.get(key, 0.0) for key, value in a.items())
        norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return dot / norm if norm else 0.0

    def nearest(self, word: str, k: int = 5) -> List[Tuple[str, float]]:
        """The k words whose rows are most cosine-similar to `word`'s row."""
        scored = [(other, self.cosine(word, other)) for other in self._cells if other != word]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]
