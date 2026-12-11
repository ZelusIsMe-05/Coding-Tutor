"""Edit distances used across doppel."""

from typing import List


def levenshtein(a: str, b: str) -> int:
    """Classic Levenshtein distance; insertions, deletions and substitutions cost 1 each."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def transposition_distance(a: str, b: str) -> int:
    """Case-insensitive optimal-string-alignment distance between two queries.

    Like Levenshtein, but swapping two adjacent characters counts as a single edit,
    and the strings are case-folded first.
    """
    a, b = a.casefold(), b.casefold()
    rows: List[List[int]] = [[j for j in range(len(b) + 1)]]
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            row[j] = min(rows[i - 1][j] + 1, row[j - 1] + 1, rows[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], rows[i - 2][j - 2] + 1)
        rows.append(row)
    return rows[-1][-1]


def similarity(a: str, b: str) -> float:
    """1 minus the transposition distance divided by the longer length; 1.0 for two empty strings."""
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - transposition_distance(a, b) / longest
