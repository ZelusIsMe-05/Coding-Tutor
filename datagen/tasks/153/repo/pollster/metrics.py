"""Scalar scores shared by the evaluation reports."""

import math
from typing import Iterable, Sequence, Tuple

# Every score the package reports is rounded to this many decimals.
SCORE_PLACES = 4


def safe_ratio(numerator: float, denominator: float) -> float:
    """numerator / denominator, or 0.0 when the denominator is zero."""
    return numerator / denominator if denominator else 0.0


def prf_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Precision, recall and F1 from true-positive, false-positive and false-negative counts.

    A zero denominator gives 0.0. F1 is computed from the unrounded precision and
    recall, then all three values are rounded to SCORE_PLACES decimals.
    """
    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    f1 = safe_ratio(2 * precision * recall, precision + recall)
    return round(precision, SCORE_PLACES), round(recall, SCORE_PLACES), round(f1, SCORE_PLACES)


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean rounded to SCORE_PLACES decimals; 0.0 for no values."""
    items = list(values)
    return round(safe_ratio(sum(items), len(items)), SCORE_PLACES)


def weighted_mean(values: Sequence[float], weights: Sequence[float]) -> float:
    """Mean of values weighted by weights, rounded to SCORE_PLACES decimals."""
    total = sum(weights)
    return round(safe_ratio(sum(v * w for v, w in zip(values, weights)), total), SCORE_PLACES)


def log_odds(probability: float) -> float:
    """Logit of a probability, clipped away from 0 and 1 so it stays finite."""
    p = min(max(probability, 1e-9), 1 - 1e-9)
    return math.log(p / (1 - p))
