"""Integer cost encoding used by tracery model tables.

A cost is the surprisal of an event in hundredths of a bit: p = 1 costs 0,
p = 0.5 costs 100 and p = 0.25 costs 200. Costs add up along a path, which
keeps model files small and decoding free of floating-point products.
"""

import math
from typing import Dict, Mapping

COST_SCALE = 100  # cost units per bit


def prob_to_cost(prob: float) -> int:
    """Encode a probability in (0, 1] as an integer cost in hundredths of a bit."""
    if not 0.0 < prob <= 1.0:
        raise ValueError(f"probability out of range: {prob}")
    return round(-math.log2(prob) * COST_SCALE)


def cost_to_logprob(cost: float) -> float:
    """Decode a cost, or a sum of costs, into a natural-log probability."""
    return -cost / COST_SCALE * math.log(2)


def costs_from_counts(counts: Mapping[str, int]) -> Dict[str, int]:
    """Turn raw event counts into relative-frequency costs; zero counts are left out."""
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("cannot build costs from empty counts")
    return {event: prob_to_cost(n / total) for event, n in counts.items() if n > 0}
