"""Agreement metrics for span annotations."""

from typing import Hashable, Set


def span_f1(first: Set[Hashable], second: Set[Hashable]) -> float:
    """Exact-match F1 between two sets of spans; 1.0 when both are empty."""
    if not first and not second:
        return 1.0
    overlap = len(first & second)
    if overlap == 0:
        return 0.0
    precision = overlap / len(first)
    recall = overlap / len(second)
    return 2 * precision * recall / (precision + recall)


def observed_agreement(first: Set[Hashable], second: Set[Hashable]) -> float:
    """Share of spans marked by either annotator that both of them marked (Jaccard)."""
    union = first | second
    if not union:
        return 1.0
    return len(first & second) / len(union)
