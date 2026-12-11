"""Similarity measures for short identifiers such as column headers and field names."""

from typing import List, Optional

WORD_SEPARATOR = "_"
PARTIAL_CAP = 0.95  # a non-identical pair never scores as high as an exact match


def word_starts(name: str) -> List[int]:
    """Return the indices at which the underscore-separated words of `name` begin."""
    return [
        i for i, ch in enumerate(name)
        if ch != WORD_SEPARATOR and (i == 0 or name[i - 1] == WORD_SEPARATOR)
    ]


def match_positions(short: str, full: str) -> Optional[List[int]]:
    """Positions in `full` matched by the characters of `short`, greedily and leftmost first.

    Returns None when `short` is not a subsequence of `full`.
    """
    positions: List[int] = []
    cursor = 0
    for ch in short:
        cursor = full.find(ch, cursor)
        if cursor < 0:
            return None
        positions.append(cursor)
        cursor += 1
    return positions


def abbreviation_score(short: str, full: str) -> float:
    """Rate in [0, 1] how plausibly `short` abbreviates `full`; both must already be cleaned.

    Identical strings score 1.0. If `short` does not start with the first letter of `full`,
    or its characters do not occur in `full` in order, the score is 0.0. Otherwise it is
    0.5 + 0.3 * len(short) / len(full) + 0.2 * (share of the words of `full` whose first
    letter is matched), capped at 0.95 and rounded to 3 decimals.
    """
    if short == full:
        return 1.0
    if not short or not full or short[0] != full[0]:
        return 0.0
    positions = match_positions(short, full)
    if positions is None:
        return 0.0
    starts = word_starts(full)
    hit = len(set(starts).intersection(positions))
    score = 0.5 + 0.3 * len(short) / len(full) + 0.2 * hit / max(len(starts), 1)
    return round(min(score, PARTIAL_CAP), 3)


def edit_distance(a: str, b: str) -> int:
    """Plain Levenshtein distance, used when reporting near-miss headers."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
