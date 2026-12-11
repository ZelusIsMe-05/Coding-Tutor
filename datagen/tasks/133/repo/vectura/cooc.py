"""Sparse co-occurrence counting and similarity lookups over word rows."""

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

from vectura.checks import check_k, check_window
from vectura.text import OOV, tokenize
from vectura.weighting import distance_weight, ppmi


class CoocMatrix:
    """Sparse symmetric word-by-word co-occurrence matrix."""

    def __init__(self) -> None:
        self._rows: Dict[str, Counter] = defaultdict(Counter)

    def add(self, word: str, context: str, weight: float) -> None:
        """Add weight to the (word, context) cell and to its mirror cell (context, word)."""
        self._rows[word][context] += weight
        if context != word:
            self._rows[context][word] += weight

    def weight(self, word: str, context: str) -> float:
        """Return the accumulated weight of a cell, 0.0 if it was never filled."""
        row = self._rows.get(word)
        return float(row[context]) if row else 0.0

    def row(self, word: str) -> Dict[str, float]:
        """Return a copy of a word's non-zero context weights."""
        return dict(self._rows.get(word, {}))

    def vocabulary(self) -> List[str]:
        """Return every row word in sorted order."""
        return sorted(self._rows)

    def total(self) -> float:
        """Sum of all cells of the matrix."""
        return float(sum(sum(row.values()) for row in self._rows.values()))

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, word: object) -> bool:
        return word in self._rows


def count_cooccurrences(sentences: Iterable[str], window: int = 2, min_count: int = 1) -> CoocMatrix:
    """
    Builds a symmetric word-by-word co-occurrence matrix from raw sentences. The window is validated before anything is counted, and an unsupported window raises the project's configuration error with its usual error code. Each sentence is tokenized the way the rest of the project tokenizes text, and every word that occurs fewer than min_count times in the whole corpus is replaced by the out-of-vocabulary placeholder, which keeps the word's position in the sentence. Every pair of tokens at most window positions apart within the same sentence is recorded once in the matrix (the matrix fills the mirrored cell itself), weighted with the project's distance-decaying context weight so that nearer neighbours count more. Windows never cross sentence boundaries, and an empty corpus gives an empty matrix.

    Input-Output Arguments
    :param sentences: Iterable[str]. Raw sentences of the corpus; each sentence is its own scope for context windows.
    :param window: int, optional. Largest distance, in tokens, between two co-occurring words. Defaults to 2.
    :param min_count: int, optional. Minimum corpus frequency a word needs to keep its own row. Defaults to 1.
    :return: CoocMatrix. The filled co-occurrence matrix.
    """
    check_window(window)
    tokenized = [tokenize(sentence) for sentence in sentences]
    frequency = Counter(token for tokens in tokenized for token in tokens)
    matrix = CoocMatrix()
    for tokens in tokenized:
        tokens = [token if frequency[token] >= min_count else OOV for token in tokens]
        for i, word in enumerate(tokens):
            for j in range(i + 1, min(i + window + 1, len(tokens))):
                matrix.add(word, tokens[j], distance_weight(j - i, window))
    return matrix


def ppmi_row(matrix: CoocMatrix, word: str) -> Dict[str, float]:
    """Re-weight one row with positive PMI, dropping zero cells."""
    total = matrix.total()
    row = matrix.row(word)
    left = sum(row.values())
    weighted = {}
    for context, joint in row.items():
        value = ppmi(joint, left, sum(matrix.row(context).values()), total)
        if value > 0:
            weighted[context] = value
    return weighted


def cosine(matrix: CoocMatrix, first: str, second: str) -> float:
    """Cosine similarity of two rows; 0.0 when either row is empty."""
    a, b = matrix.row(first), matrix.row(second)
    dot = sum(value * b.get(context, 0.0) for context, value in a.items())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def most_similar(matrix: CoocMatrix, word: str, k: int = 5) -> List[Tuple[str, float]]:
    """Return the k rows most cosine-similar to word, best first, ties alphabetical."""
    check_k(k)
    if word not in matrix:
        return []
    scored = [(other, cosine(matrix, word, other))
              for other in matrix.vocabulary() if other not in (word, OOV)]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]
