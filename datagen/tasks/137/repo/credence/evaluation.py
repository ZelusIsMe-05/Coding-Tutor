"""Confusion matrices and summary scores for classifier evaluation."""

from typing import List, NamedTuple, Sequence

from credence.labels import LabelEncoder

Matrix = List[List[int]]


class ConfusionCell(NamedTuple):
    """One confusion-matrix cell: `count` documents of class `gold` were labelled `predicted`."""

    predicted: str
    gold: str
    count: int


def confusion_matrix(gold: Sequence[str], predicted: Sequence[str], encoder: LabelEncoder) -> Matrix:
    """Count label pairs into a square matrix indexed by encoder ids.

    The layout is the system-output view: rows are predicted labels and columns are
    gold labels, so ``matrix[p][g]`` counts documents predicted ``p`` whose gold label is ``g``.
    """
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted must have the same length")
    size = len(encoder)
    matrix = [[0] * size for _ in range(size)]
    for gold_label, predicted_label in zip(gold, predicted):
        matrix[encoder.encode(predicted_label)][encoder.encode(gold_label)] += 1
    return matrix


def accuracy(matrix: Matrix) -> float:
    """Share of documents on the diagonal; 0.0 for an empty matrix."""
    total = sum(sum(row) for row in matrix)
    if total == 0:
        return 0.0
    return sum(matrix[i][i] for i in range(len(matrix))) / total


def precision_by_label(matrix: Matrix, encoder: LabelEncoder) -> dict:
    """Precision of every label that was predicted at least once (row-wise)."""
    scores = {}
    for p, row in enumerate(matrix):
        predicted_total = sum(row)
        if predicted_total:
            scores[encoder.decode(p)] = row[p] / predicted_total
    return scores
