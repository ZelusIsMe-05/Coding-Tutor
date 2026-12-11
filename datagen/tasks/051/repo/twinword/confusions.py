"""Letters that transcribers of handwritten registers commonly confuse."""

from typing import FrozenSet, List

from twinword.units import to_units

_CONFUSED: List[FrozenSet[str]] = [frozenset(pair) for pair in ("un", "uv", "ij", "il", "ce", "ao")]


def is_confusable(a: str, b: str) -> bool:
    """True if two different lower-case letters are often mistaken for each other."""
    return a != b and frozenset((a, b)) in _CONFUSED


def substitution_units(a: str, b: str) -> int:
    """Cost units of reading letter b where a was written.

    Free when equal, a quarter edit for confusable letters, one edit otherwise.
    """
    if a == b:
        return 0
    if is_confusable(a, b):
        return to_units(0.25)
    return to_units(1.0)
