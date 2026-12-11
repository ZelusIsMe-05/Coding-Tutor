"""Ordering rules and rank-based scores shared by every neighbour query in semfield."""

from typing import Sequence, Tuple

# Vectors are stored as float32, so digits beyond this precision are storage noise.
SIMILARITY_DIGITS = 4

Candidate = Tuple[float, int]


def neighbour_key(candidate: Candidate) -> Tuple[float, int]:
    """Sort key for ``(similarity, row)`` candidates: higher similarity first, compared at
    SIMILARITY_DIGITS decimals; ties go to the lower row, i.e. the more frequent word."""
    similarity, row = candidate
    return (-round(similarity, SIMILARITY_DIGITS), row)


def reciprocal_rank(ranked: Sequence[str], expected: str) -> float:
    """Return 1/position of the expected word in a ranking, or 0.0 when it is missing."""
    for position, word in enumerate(ranked, start=1):
        if word == expected:
            return 1.0 / position
    return 0.0


def overlap_at_k(first: Sequence[str], second: Sequence[str], k: int) -> float:
    """Share of the top-k items that two rankings have in common."""
    if k <= 0:
        raise ValueError("k must be positive")
    return len(set(first[:k]) & set(second[:k])) / k
