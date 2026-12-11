"""Context weighting schemes for co-occurrence counting."""

import math


def distance_weight(distance: int, window: int) -> float:
    """Linearly decaying weight of a context word `distance` positions away.

    Equals (window - distance + 1) / window, so the nearest neighbour weighs 1.0.
    """
    if not 1 <= distance <= window:
        raise ValueError(f"distance {distance} is outside the window {window}")
    return (window - distance + 1) / window


def ppmi(joint: float, left: float, right: float, total: float) -> float:
    """Positive pointwise mutual information of a cell given its marginals and the grand total."""
    if joint <= 0 or left <= 0 or right <= 0:
        return 0.0
    return max(0.0, math.log2(joint * total / (left * right)))
