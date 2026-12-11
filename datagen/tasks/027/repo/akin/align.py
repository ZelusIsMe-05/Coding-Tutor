"""Case-insensitive Levenshtein alignment of two strings."""

from typing import List, Tuple


def _sub_cost(a: str, b: str) -> int:
    """Characters that differ only in case are aligned for free."""
    return 0 if a.casefold() == b.casefold() else 1


def cost_table(source: str, target: str) -> List[List[int]]:
    """Edit costs between every prefix of source and every prefix of target."""
    table = [[0] * (len(target) + 1) for _ in range(len(source) + 1)]
    for i in range(len(source) + 1):
        table[i][0] = i
    for j in range(len(target) + 1):
        table[0][j] = j
    for i in range(1, len(source) + 1):
        for j in range(1, len(target) + 1):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + _sub_cost(source[i - 1], target[j - 1]),
            )
    return table


def align(source: str, target: str) -> List[Tuple[str, str, str]]:
    """Optimal alignment as (op, source_char, target_char) steps, left to right.

    op is "M" for characters equal up to case, "S" for a substitution, "D" for a
    character only in source (target_char is "") and "I" for a character only in
    target (source_char is ""). Ties prefer M/S, then D, then I, from the end."""
    table = cost_table(source, target)
    i, j = len(source), len(target)
    steps: List[Tuple[str, str, str]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = _sub_cost(source[i - 1], target[j - 1])
            if table[i][j] == table[i - 1][j - 1] + cost:
                steps.append(("M" if cost == 0 else "S", source[i - 1], target[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and table[i][j] == table[i - 1][j] + 1:
            steps.append(("D", source[i - 1], ""))
            i -= 1
        else:
            steps.append(("I", "", target[j - 1]))
            j -= 1
    steps.reverse()
    return steps


def distance(source: str, target: str) -> int:
    """Case-insensitive edit distance."""
    return cost_table(source, target)[-1][-1]


def ratio(source: str, target: str) -> float:
    """Similarity in [0, 1]: one minus the distance over the longer length."""
    longest = max(len(source), len(target))
    return 1.0 if longest == 0 else 1.0 - distance(source, target) / longest
