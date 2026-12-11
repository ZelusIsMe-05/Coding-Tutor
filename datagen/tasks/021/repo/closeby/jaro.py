"""Jaro and Jaro-Winkler similarity for short strings."""

from typing import Tuple

WINKLER_SCALE = 0.1
WINKLER_MAX_PREFIX = 4
WINKLER_THRESHOLD = 0.7


def _matches(a: str, b: str) -> Tuple[int, float]:
    """Return the number of matching characters and the Jaro transposition count."""
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    used = [False] * len(b)
    a_matched = []
    for i, ch in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not used[j] and b[j] == ch:
                used[j] = True
                a_matched.append(ch)
                break
    b_matched = [b[j] for j in range(len(b)) if used[j]]
    out_of_order = sum(x != y for x, y in zip(a_matched, b_matched))
    return len(a_matched), out_of_order / 2


def jaro(a: str, b: str) -> float:
    """Jaro similarity in [0, 1]: 1.0 for identical strings, 0.0 when nothing matches."""
    if a == b:
        return 1.0
    matched, transpositions = _matches(a, b)
    if matched == 0:
        return 0.0
    return (matched / len(a) + matched / len(b) + (matched - transpositions) / matched) / 3


def jaro_winkler(a: str, b: str) -> float:
    """Jaro similarity boosted by 0.1 per shared leading character (at most four).

    The boost is only applied when the plain Jaro score is above 0.7. Comparison is
    case-sensitive.
    """
    score = jaro(a, b)
    if score <= WINKLER_THRESHOLD:
        return score
    prefix = 0
    for x, y in zip(a[:WINKLER_MAX_PREFIX], b[:WINKLER_MAX_PREFIX]):
        if x != y:
            break
        prefix += 1
    return score + prefix * WINKLER_SCALE * (1.0 - score)
