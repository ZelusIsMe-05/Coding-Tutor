"""Minimum-cost alignment of reference and hypothesis units."""

from typing import List, Sequence, Tuple

SUB_COST = 4
INS_COST = 3
DEL_COST = 3

_Cell = Tuple[int, int, int, int, int]  # (cost, hits, substitutions, deletions, insertions)


def align_tokens(reference: Sequence[str], hypothesis: Sequence[str]) -> Tuple[int, int, int, int]:
    """Align two unit sequences with sclite-style costs (substitution 4, insertion 3, deletion 3).

    Returns (hits, substitutions, deletions, insertions) of a cheapest alignment, so a deletion
    plus an insertion (cost 6) is preferred over two substitutions (cost 8).
    """
    prev: List[_Cell] = [(j * INS_COST, 0, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i in range(1, len(reference) + 1):
        cur: List[_Cell] = [(i * DEL_COST, 0, 0, i, 0)]
        for j in range(1, len(hypothesis) + 1):
            cost, h, s, d, n = prev[j - 1]
            if reference[i - 1] == hypothesis[j - 1]:
                diagonal = (cost, h + 1, s, d, n)
            else:
                diagonal = (cost + SUB_COST, h, s + 1, d, n)
            cost, h, s, d, n = prev[j]
            delete = (cost + DEL_COST, h, s, d + 1, n)
            cost, h, s, d, n = cur[j - 1]
            insert = (cost + INS_COST, h, s, d, n + 1)
            cur.append(min((diagonal, delete, insert), key=lambda cell: cell[0]))
        prev = cur
    _, hits, substitutions, deletions, insertions = prev[-1]
    return hits, substitutions, deletions, insertions
