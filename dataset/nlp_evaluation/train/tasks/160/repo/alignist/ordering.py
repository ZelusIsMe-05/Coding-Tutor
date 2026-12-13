"""Sort keys shared by every alignist report, so that ties are always broken the same way."""

from typing import Tuple

from alignist.spans import Span


def pair_priority(gold: Span, predicted: Span, shared: int) -> Tuple[int, bool, int, int, int]:
    """Sort key for candidate (gold, predicted) span pairs, best pair first.

    Order: more shared tokens, then pairs whose labels agree, then the shorter
    predicted span, then the earlier gold start, then the earlier predicted start.
    """
    return (-shared, gold.label != predicted.label, predicted.length, gold.start, predicted.start)


def system_order(name: str, score: float) -> Tuple[float, str]:
    """Sort key for leaderboard rows: higher score first, then system name case-insensitively."""
    return (-score, name.casefold())


def segment_order(segment_id: str, error_rate: float) -> Tuple[float, int, str]:
    """Sort key for per-segment error listings: worst first, then by the number inside the id."""
    digits = "".join(ch for ch in segment_id if ch.isdigit())
    return (-error_rate, int(digits) if digits else -1, segment_id)
