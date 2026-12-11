"""Ordering rules shared by every ranked list of matches in closeby."""

from typing import Iterable, List, Tuple

SCORE_DIGITS = 2


def shortlist_key(candidate: str, score: float) -> Tuple[float, int, str]:
    """Sort key for fuzzy matches, best first.

    Scores are compared rounded to two decimals, so near-equal scores tie; ties go to the
    shorter candidate, then to case-insensitive alphabetical order.
    """
    return (-round(score, SCORE_DIGITS), len(candidate), candidate.casefold())


def sort_matches(pairs: Iterable[Tuple[str, float]]) -> List[Tuple[str, float]]:
    """Sort (candidate, score) pairs best first with the shared match ordering."""
    return sorted(pairs, key=lambda pair: shortlist_key(*pair))
