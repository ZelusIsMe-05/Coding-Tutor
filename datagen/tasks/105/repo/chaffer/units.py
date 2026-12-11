"""Conversions between the score units used across chaffer.

Model weights and scores are kept in bits (base-2 logarithms); reports show percentages.
"""

import math

LN2 = math.log(2.0)


def bits_to_nats(bits: float) -> float:
    """Convert a base-2 log quantity into natural-log units."""
    return bits * LN2


def nats_to_bits(nats: float) -> float:
    """Convert a natural-log quantity into base-2 units."""
    return nats / LN2


def bits_to_probability(bits: float) -> float:
    """Turn log-odds measured in bits into the probability of the positive class."""
    if bits >= 0:
        return 1.0 / (1.0 + 2.0 ** -bits)
    odds = 2.0 ** bits
    return odds / (1.0 + odds)


def probability_to_bits(p: float) -> float:
    """Inverse of bits_to_probability; p must lie strictly between 0 and 1."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"probability must be in (0, 1), got {p}")
    return math.log2(p / (1.0 - p))


def as_percent(p: float, digits: int = 1) -> float:
    """Express a probability as a percentage rounded to `digits` decimals."""
    return round(100.0 * p, digits)
