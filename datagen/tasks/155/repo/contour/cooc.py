"""Word-by-context co-occurrence counts collected from tokenized sentences."""

from collections import Counter
from typing import Dict, Iterable, List, Sequence


class UnknownWordError(KeyError):
    """Raised when a word has no co-occurrence counts in a table; ``word`` holds it."""

    def __init__(self, word: str) -> None:
        super().__init__(word)
        self.word = word

    def __str__(self) -> str:
        return f"no co-occurrence counts for {self.word!r}"


class CooccurrenceTable:
    """Sparse matrix of how often each word appears near each context word."""

    def __init__(self) -> None:
        self._rows: Dict[str, Counter] = {}

    @classmethod
    def from_sentences(
        cls, sentences: Iterable[Sequence[str]], window: int = 2
    ) -> "CooccurrenceTable":
        """Count every pair of tokens at most ``window`` positions apart, in both directions."""
        table = cls()
        for tokens in sentences:
            for i, word in enumerate(tokens):
                lo, hi = max(0, i - window), min(len(tokens), i + window + 1)
                for j in range(lo, hi):
                    if j != i:
                        table.add(word, tokens[j])
        return table

    def add(self, word: str, context: str, count: int = 1) -> None:
        """Add ``count`` co-occurrences of ``word`` with ``context``."""
        if count <= 0:
            raise ValueError("count must be positive")
        self._rows.setdefault(word, Counter())[context] += count

    def row(self, word: str) -> Counter:
        """Context counts of a word (an empty Counter for an unseen word)."""
        return Counter(self._rows.get(word, {}))

    def context_totals(self) -> Counter:
        """How often each context occurs, summed over all words."""
        totals: Counter = Counter()
        for row in self._rows.values():
            totals.update(row)
        return totals

    def total(self) -> int:
        """Sum of all counts in the table."""
        return sum(sum(row.values()) for row in self._rows.values())

    def words(self) -> List[str]:
        """Words that have at least one count, alphabetically."""
        return sorted(self._rows)

    def __contains__(self, word: object) -> bool:
        return word in self._rows

    def __len__(self) -> int:
        return len(self._rows)
