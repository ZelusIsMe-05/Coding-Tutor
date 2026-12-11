"""Pairwise distance memo shared by the matching code."""

from typing import Dict, Tuple


def osa_distance(a: str, b: str) -> int:
    """Optimal string alignment distance: insertions, deletions, substitutions and
    swaps of two adjacent characters each cost 1."""
    rows, cols = len(a) + 1, len(b) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            table[i][j] = min(table[i - 1][j] + 1,
                              table[i][j - 1] + 1,
                              table[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                table[i][j] = min(table[i][j], table[i - 2][j - 2] + 1)
    return table[-1][-1]


class DistanceMemo:
    """Remembers distances between pairs of strings so repeated comparisons are free."""

    def __init__(self) -> None:
        self._table: Dict[Tuple[str, str], int] = {}
        self.hits = 0
        self.misses = 0

    def lookup(self, a: str, b: str) -> int:
        """Return the optimal-string-alignment distance between a and b (an adjacent swap costs 1).
        The pair is unordered, so (a, b) and (b, a) share one entry; every call counts
        one hit (already stored) or one miss (computed now) on the memo."""
        key = (a, b) if a <= b else (b, a)
        if key in self._table:
            self.hits += 1
        else:
            self.misses += 1
            self._table[key] = osa_distance(*key)
        return self._table[key]

    def hit_rate(self) -> float:
        """Share of lookups answered from the memo, 0.0 before any lookup."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def clear(self) -> None:
        """Forget every stored distance and reset the counters."""
        self._table.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._table)
