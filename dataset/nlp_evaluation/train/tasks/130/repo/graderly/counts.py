"""Match counts and the precision, recall and F-score derived from them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MatchCounts:
    """Immutable true positive / false positive / false negative counts; supports `+`."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "MatchCounts") -> "MatchCounts":
        if not isinstance(other, MatchCounts):
            return NotImplemented
        return MatchCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        predicted = self.tp + self.fp
        return self.tp / predicted if predicted else 0.0

    @property
    def recall(self) -> float:
        expected = self.tp + self.fn
        return self.tp / expected if expected else 0.0

    def f_beta(self, beta: float = 1.0) -> float:
        """Weighted harmonic mean of precision and recall; 0.0 when both are zero."""
        p, r = self.precision, self.recall
        if p == 0.0 and r == 0.0:
            return 0.0
        b2 = beta * beta
        return (1 + b2) * p * r / (b2 * p + r)
