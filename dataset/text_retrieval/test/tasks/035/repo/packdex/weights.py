"""Field boosts and the fixed-point format in which term frequencies are stored."""

from typing import Mapping

# How much one occurrence of a term counts in each field of a document.
FIELD_BOOST = {"title": 1.5, "body": 1.0, "tags": 0.5}
# Stored frequencies are whole numbers of quarter occurrences.
TF_UNITS = 4
# Largest value that fits the unsigned 16-bit slot of a posting.
MAX_RAW_TF = 0xFFFF


def weighted_tf(field_counts: Mapping[str, int]) -> float:
    """Boosted term frequency: each field's count times its boost; unknown fields count 1.0."""
    return sum(count * FIELD_BOOST.get(field, 1.0) for field, count in field_counts.items())


def encode_tf(tf: float) -> int:
    """Store a weighted frequency as a whole number of quarter occurrences, capped at 16 bits."""
    if tf < 0:
        raise ValueError("term frequency cannot be negative")
    return min(round(tf * TF_UNITS), MAX_RAW_TF)


def decode_tf(raw: int) -> float:
    """Turn a stored value (quarter occurrences) back into a weighted term frequency."""
    return raw / TF_UNITS
