"""Segment-level comparison of a candidate system against a baseline."""

import heapq
import math
from statistics import fmean
from typing import Iterable, List, Sequence, Tuple

ScoredRow = Tuple[str, float, float]


class PairedComparison:
    """Compares two systems scored with the same metric on the same segments."""

    def __init__(self, metric: str, scale: float = 1.0) -> None:
        if scale <= 0:
            raise ValueError("scale must be positive")
        self.metric = metric
        self._scale = scale

    def _validate_row(self, position: int, row: Sequence) -> ScoredRow:
        """Check one (segment_id, baseline, candidate) row and return it with float scores.

        Raises ValueError tagged [CMP-01] when the row is not a triple, [CMP-02] when a score
        is missing, non-numeric or NaN, and [CMP-03] when a score lies outside [0, scale].
        Messages read "[CMP-0x] <metric>: row <position> ...".
        """
        if not isinstance(row, (tuple, list)) or len(row) != 3:
            raise ValueError(f"[CMP-01] {self.metric}: row {position} is not a "
                             f"(segment, baseline, candidate) triple")
        segment, *scores = row
        checked = []
        for score in scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)) or math.isnan(score):
                raise ValueError(f"[CMP-02] {self.metric}: row {position} has a non-numeric score {score!r}")
            if not 0 <= score <= self._scale:
                raise ValueError(f"[CMP-03] {self.metric}: row {position} score {score} is outside "
                                 f"[0, {self._scale}]")
            checked.append(float(score))
        return str(segment), checked[0], checked[1]

    def mean_delta(self, rows: Iterable[Sequence]) -> float:
        """Average candidate-minus-baseline score over all rows; 0.0 when there are none."""
        checked = (self._validate_row(pos, row) for pos, row in enumerate(rows, 1))
        deltas = [candidate - baseline for _, baseline, candidate in checked]
        return fmean(deltas) if deltas else 0.0

    def worst_regressions(self, rows: Iterable[Sequence], k: int = 3) -> List[Tuple[str, float]]:
        """
        Finds the segments on which the candidate system lost the most against the baseline. Every row is checked exactly as by the other comparison methods (rows are numbered from 1 in file order), so a malformed row anywhere in the input raises the comparison's usual coded error, even when k is zero or the row would not be selected. Only segments where the candidate scores strictly lower than the baseline count as regressions. The result holds at most k of them, ordered by the size of the drop, largest first; equal drops keep the order in which their rows appeared.

        Input-Output Arguments
        :param self: PairedComparison. The comparison, which knows the metric name and the score scale.
        :param rows: Iterable[Sequence]. (segment_id, baseline_score, candidate_score) rows in file order.
        :param k: int, optional. Maximum number of regressions to report. Defaults to 3.
        :return: List[Tuple[str, float]]. (segment_id, candidate minus baseline) pairs, all negative, largest drop first. Empty if there is no regression or k is not positive.
        """
        heap: List[Tuple[float, int, str]] = []
        for position, row in enumerate(rows, 1):
            segment, baseline, candidate = self._validate_row(position, row)
            drop = baseline - candidate
            if drop <= 0 or k <= 0:
                continue
            entry = (drop, -position, segment)
            if len(heap) < k:
                heapq.heappush(heap, entry)
            else:
                heapq.heappushpop(heap, entry)
        ranked = sorted(heap, key=lambda item: (-item[0], -item[1]))
        return [(segment, -drop) for drop, _, segment in ranked]

    def win_loss(self, rows: Iterable[Sequence]) -> Tuple[int, int, int]:
        """Count segments where the candidate wins, loses and ties against the baseline."""
        wins = losses = ties = 0
        for pos, row in enumerate(rows, 1):
            _, baseline, candidate = self._validate_row(pos, row)
            if candidate > baseline:
                wins += 1
            elif candidate < baseline:
                losses += 1
            else:
                ties += 1
        return wins, losses, ties
