"""Conversions between raw cosine values and the similarity points shown to users."""

import math


def similarity_points(cosine: float) -> int:
    """Map a cosine in [-1, 1] linearly onto 0-100 similarity points, rounding half up.

    A cosine of -1 is 0 points, 0 is 50 points and 1 is 100 points.
    """
    clamped = max(-1.0, min(1.0, cosine))
    return int(math.floor((clamped + 1.0) * 50.0 + 0.5))


def points_to_cosine(points: float) -> float:
    """Inverse of similarity_points (without the rounding)."""
    if not 0 <= points <= 100:
        raise ValueError("similarity points must lie between 0 and 100")
    return points / 50.0 - 1.0
