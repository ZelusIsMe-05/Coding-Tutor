"""Corpus-level BLEU computed from statistics accumulated segment by segment."""

import math
from collections import Counter
from typing import List, Sequence, Tuple

# Pseudo-count used in place of zero matches so that one empty order does not zero the score.
FLOOR_EPSILON = 0.1


def stat_slots(order: int) -> Tuple[int, int]:
    """Positions of the (clipped matches, hypothesis n-grams) counters of an n-gram order.

    A statistics vector holds the hypothesis length at position 0 and the effective reference
    length at position 1, followed by the two counters of order 1, then of order 2, and so on.
    """
    if order < 1:
        raise ValueError("n-gram orders start at 1")
    return 2 * order, 2 * order + 1


class CorpusBleu:
    """Accumulates BLEU sufficient statistics and scores the whole corpus at once.

    The statistics live in one flat integer vector laid out as described by stat_slots, which
    makes scorers cheap to copy, merge and serialize.
    """

    def __init__(self, max_order: int = 4, lowercase: bool = False) -> None:
        if max_order < 1:
            raise ValueError("max_order must be at least 1")
        self._max_order = max_order
        self._lowercase = bool(lowercase)
        self._totals: List[int] = [0] * (2 + 2 * max_order)

    @property
    def max_order(self) -> int:
        """Highest n-gram order counted; fixed when the scorer is created."""
        return self._max_order

    @property
    def lowercase(self) -> bool:
        """Whether segments are lower-cased before their n-grams are counted."""
        return self._lowercase

    @lowercase.setter
    def lowercase(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("lowercase must be a bool")
        if value != self._lowercase and any(self._totals):
            raise RuntimeError("cannot change case handling after statistics were collected")
        self._lowercase = value

    def reset(self) -> None:
        """Forget all accumulated statistics, keeping the configuration."""
        self._totals = [0] * len(self._totals)

    def record_segment(self, hypothesis: str, references: Sequence[str]) -> None:
        """
        Adds one hypothesis and its references to the scorer's running corpus statistics, so that the corpus-level scores take the segment into account. Hypothesis and references are split on whitespace, after lower-casing them when the scorer is set to ignore case. The hypothesis length and the effective reference length (the reference length closest to the hypothesis length, the shorter one on ties) are added to the length counters. Then, for every n-gram order the scorer counts, the clipped n-gram matches (each distinct hypothesis n-gram counts at most as often as it occurs in a single reference, taking the most generous reference) and the number of hypothesis n-grams are added to that order's counters. Raises ValueError when no reference is given.

        Input-Output Arguments
        :param self: CorpusBleu. The scorer that holds the configuration and the accumulated statistics.
        :param hypothesis: str. The system output for one segment.
        :param references: Sequence[str]. One or more reference translations of the segment.
        :return: None. The statistics are updated in place.
        """
        if not references:
            raise ValueError("at least one reference is required")
        if self.lowercase:
            hypothesis = hypothesis.lower()
            references = [ref.lower() for ref in references]
        hyp = hypothesis.split()
        refs = [ref.split() for ref in references]
        closest = min((abs(len(ref) - len(hyp)), len(ref)) for ref in refs)[1]
        self._totals[0] += len(hyp)
        self._totals[1] += closest
        for n in range(1, self.max_order + 1):
            hyp_counts = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            max_ref: Counter = Counter()
            for ref in refs:
                max_ref |= Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
            match_slot, total_slot = stat_slots(n)
            self._totals[match_slot] += sum(min(count, max_ref[gram]) for gram, count in hyp_counts.items())
            self._totals[total_slot] += max(len(hyp) - n + 1, 0)

    def precisions(self) -> List[float]:
        """Clipped n-gram precision of each order as a fraction (0.0 for an order with no n-grams)."""
        result = []
        for n in range(1, self._max_order + 1):
            match_slot, total_slot = stat_slots(n)
            total = self._totals[total_slot]
            result.append(self._totals[match_slot] / total if total else 0.0)
        return result

    @property
    def length_ratio(self) -> float:
        """Hypothesis length divided by effective reference length (0.0 before any reference word)."""
        hyp_len, ref_len = self._totals[0], self._totals[1]
        return hyp_len / ref_len if ref_len else 0.0

    @property
    def bleu(self) -> float:
        """Corpus BLEU on a 0-100 scale, with floor smoothing for orders that have no match."""
        hyp_len, ref_len = self._totals[0], self._totals[1]
        if hyp_len == 0:
            return 0.0
        log_sum = 0.0
        for n in range(1, self._max_order + 1):
            match_slot, total_slot = stat_slots(n)
            matches, total = self._totals[match_slot], self._totals[total_slot]
            if total == 0:
                return 0.0
            log_sum += math.log((matches or FLOOR_EPSILON) / total)
        brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
        return 100.0 * brevity * math.exp(log_sum / self._max_order)

    def merge(self, other: "CorpusBleu") -> None:
        """Add the statistics of another scorer with the same configuration into this one."""
        if other.max_order != self._max_order or other.lowercase != self._lowercase:
            raise ValueError("cannot merge scorers with different configurations")
        self._totals = [a + b for a, b in zip(self._totals, other._totals)]
