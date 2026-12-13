"""Rolling evaluation of a deployed text classifier on a stream of labelled messages.

Moderators label a sample of the messages the classifier has already routed. The
scorecard keeps only the most recent labelled predictions, so precision, recall and
F1 describe how the classifier behaves now rather than over its whole history.
"""

from collections import deque
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from sluice.labels import build_label_space


class StaleLabelError(KeyError):
    """Raised when a gold label is not one of the labels a scorecard was built for."""


class RollingScorecard:
    """Confusion counts over the most recent labelled predictions of one classifier.

    Rows are gold labels and columns are predicted labels, both in label-space order;
    one extra last column collects predictions that fall outside the label space.
    """

    def __init__(self, labels: Iterable[str], window: int = 200) -> None:
        if window <= 0:
            raise ValueError("window must be positive")
        self._labels, self._index = build_label_space(labels)
        width = len(self._labels)
        self._grid: List[List[int]] = [[0] * width for _ in range(len(self._index))]
        self._recent: Deque[Tuple[int, int]] = deque(maxlen=window)

    @classmethod
    def from_pairs(cls, labels: Iterable[str], pairs: Iterable[Tuple[str, str]],
                   window: int = 200) -> "RollingScorecard":
        """Build a scorecard and feed it (gold, predicted) pairs, oldest first."""
        card = cls(labels, window=window)
        for gold, predicted in pairs:
            card.observe(gold, predicted)
        return card

    def __len__(self) -> int:
        return len(self._recent)

    @property
    def window(self) -> int:
        """Maximum number of observations the scorecard remembers."""
        return self._recent.maxlen or 0

    @property
    def labels(self) -> List[str]:
        """The real labels in label-space order, without the out-of-space column."""
        return self._labels[:-1]

    def observe(self, gold: str, predicted: str) -> Optional[Tuple[str, str]]:
        """
        Records one moderator-labelled prediction in the rolling window. A gold label that is not one of the scorecard's labels is rejected with the module's own exception for unknown gold labels, and nothing is recorded in that case. A predicted label outside the label space is not an error: it is counted in the out-of-space column instead. When the window already holds its maximum number of observations, the oldest observation is evicted first and its count is removed, so every score only describes the most recent observations.

        Input-Output Arguments
        :param self: RollingScorecard. The scorecard that holds the label space, the window and the confusion counts.
        :param gold: str. The label a moderator assigned to the message.
        :param predicted: str. The label the classifier assigned to the message.
        :return: Optional[Tuple[str, str]]. The evicted observation as a (gold, predicted) pair of label names, where a prediction that was outside the label space appears under the out-of-space name, or None if the window was not full yet.
        """
        if gold not in self._index:
            raise StaleLabelError(gold)
        row = self._index[gold]
        col = self._index.get(predicted, len(self._index))
        evicted = None
        if len(self._recent) == self._recent.maxlen:
            old_row, old_col = self._recent.popleft()
            self._grid[old_row][old_col] -= 1
            evicted = (self._labels[old_row], self._labels[old_col])
        self._recent.append((row, col))
        self._grid[row][col] += 1
        return evicted

    def count(self, gold: str, predicted: str) -> int:
        """Recent observations with this gold label and this prediction.

        Any prediction outside the label space, including the out-of-space name, reads the last column.
        """
        row = self._index[gold]
        return self._grid[row][self._index.get(predicted, len(self._index))]

    def matrix(self) -> Dict[str, Dict[str, int]]:
        """Nested gold -> predicted -> count view of the window, out-of-space column included."""
        return {
            gold: {pred: self._grid[r][c] for c, pred in enumerate(self._labels)}
            for r, gold in enumerate(self._labels[:-1])
        }

    def precision(self, label: str) -> float:
        """Share of recent predictions of `label` that were right; 0.0 if it was never predicted."""
        col = self._index[label]
        predicted = sum(row[col] for row in self._grid)
        return self._grid[col][col] / predicted if predicted else 0.0

    def recall(self, label: str) -> float:
        """Share of recent gold `label` items predicted correctly; 0.0 if the label never occurred."""
        row = self._index[label]
        support = sum(self._grid[row])
        return self._grid[row][row] / support if support else 0.0

    def f1(self, label: str) -> float:
        """Harmonic mean of precision and recall for one label."""
        p, r = self.precision(label), self.recall(label)
        return 2 * p * r / (p + r) if p + r else 0.0

    def macro_f1(self) -> float:
        """Unweighted mean F1 over the labels that occur as gold labels in the window."""
        present = [label for label, r in self._index.items() if sum(self._grid[r])]
        if not present:
            return 0.0
        return sum(self.f1(label) for label in present) / len(present)


def failing_labels(card: RollingScorecard, min_recall: float, min_support: int = 1) -> List[str]:
    """Labels with enough recent gold items whose recall fell below `min_recall`, worst first."""
    matrix = card.matrix()
    flagged = []
    for label in card.labels:
        if sum(matrix[label].values()) >= min_support and card.recall(label) < min_recall:
            flagged.append((card.recall(label), label))
    return [label for _, label in sorted(flagged)]
