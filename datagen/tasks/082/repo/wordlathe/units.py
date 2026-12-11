"""Frequency units used by wordlathe lexicons.

Lexicon rows store raw counts from the reference corpus; reports express
frequencies per million words of that corpus.
"""

import math

REFERENCE_CORPUS_TOKENS = 2_500_000


def per_million(count: int) -> float:
    """Convert a raw count in the reference corpus (2.5 million tokens) to occurrences per million words."""
    return count * 1_000_000 / REFERENCE_CORPUS_TOKENS


def count_from_per_million(value: float) -> int:
    """Inverse of per_million, rounded to the nearest whole count."""
    return round(value * REFERENCE_CORPUS_TOKENS / 1_000_000)


def zipf_value(count: int) -> float:
    """Zipf-scale value of a raw count (log10 of the frequency per billion words); 0.0 for a zero count."""
    if count <= 0:
        return 0.0
    return math.log10(per_million(count)) + 3.0
