"""Error analysis reports built on top of confusion matrices."""

from typing import Dict, List, Sequence

from credence.evaluation import ConfusionCell, Matrix
from credence.labels import LabelEncoder


def gold_support(matrix: Matrix) -> List[int]:
    """Number of gold documents per label id, i.e. the column sums of a confusion matrix."""
    size = len(matrix)
    return [sum(matrix[p][g] for p in range(size)) for g in range(size)]


def recall_by_label(matrix: Matrix, encoder: LabelEncoder) -> Dict[str, float]:
    """Recall of every label with gold support; labels absent from the gold data are skipped."""
    support = gold_support(matrix)
    return {encoder.decode(g): matrix[g][g] / n for g, n in enumerate(support) if n}


def most_confused(matrix: Matrix, encoder: LabelEncoder, k: int = 3) -> List[ConfusionCell]:
    """
    Lists the most serious kinds of misclassification in a confusion matrix built by the evaluation module. Only off-diagonal cells with a non-zero count are considered. Each cell is ranked by its error rate, the cell count divided by the number of gold documents that carry the cell's gold label, highest first. Ties are broken by the larger count, then by the encoder id of the gold label, then by the encoder id of the predicted label (lower ids first). Returns an empty list when the matrix holds no errors and raises ValueError when k is smaller than 1.

    Input-Output Arguments
    :param matrix: Matrix. A square confusion matrix as produced by the evaluation module, indexed by encoder ids.
    :param encoder: LabelEncoder. The encoder whose ids index the matrix.
    :param k: int, optional. The maximum number of cells to return. Defaults to 3.
    :return: List[ConfusionCell]. The top-ranked cells as the evaluation module's cell records, with label names instead of ids, most serious first.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    support = gold_support(matrix)
    ranked = []
    for p, row in enumerate(matrix):
        for g, count in enumerate(row):
            if p != g and count:
                ranked.append((count / support[g], count, g, p))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    return [
        ConfusionCell(predicted=encoder.decode(p), gold=encoder.decode(g), count=count)
        for _, count, g, p in ranked[:k]
    ]


def format_confusions(cells: Sequence[ConfusionCell]) -> str:
    """Render cells one per line as 'gold -> predicted: count'."""
    return "\n".join(f"{cell.gold} -> {cell.predicted}: {cell.count}" for cell in cells)
