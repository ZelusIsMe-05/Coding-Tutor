"""Word alignment with the NIST scoring weights."""

from typing import Sequence, Tuple

SUB_COST = 4
DEL_COST = 3
INS_COST = 3


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> Tuple[int, int, int, int]:
    """
    Align hypothesis words to reference words with the NIST weights (match 0,
    substitution 4, deletion 3, insertion 3) and count the operations of the
    cheapest alignment, returned as (hits, substitutions, deletions, insertions).
    Among equally cheap alignments the one with more hits wins.
    """
    # every cell holds (cost, hits, substitutions, deletions, insertions)
    prev = [(j * INS_COST, 0, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i in range(1, len(reference) + 1):
        cur = [(i * DEL_COST, 0, 0, i, 0)]
        for j in range(1, len(hypothesis) + 1):
            cost, hits, subs, dels, ins = prev[j - 1]
            if reference[i - 1] == hypothesis[j - 1]:
                diagonal = (cost, hits + 1, subs, dels, ins)
            else:
                diagonal = (cost + SUB_COST, hits, subs + 1, dels, ins)
            up = prev[j]
            left = cur[j - 1]
            deletion = (up[0] + DEL_COST, up[1], up[2], up[3] + 1, up[4])
            insertion = (left[0] + INS_COST, left[1], left[2], left[3], left[4] + 1)
            cur.append(min((diagonal, deletion, insertion), key=lambda cell: (cell[0], -cell[1])))
        prev = cur
    _, hits, subs, dels, ins = prev[-1]
    return hits, subs, dels, ins
