"""Bag-of-words features over a fitted vocabulary kept in sorted order."""

import re
from bisect import bisect_left
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

SparseVector = List[Tuple[int, int]]

DEFAULT_STOP_WORDS = frozenset({"a", "an", "the", "and", "or", "is", "are", "to", "of", "it"})

_ELONGATED = re.compile(r"(.)\1{2,}")
_DIGITS = re.compile(r"\d+")
_PIECES = re.compile(r"[a-z0]+|!")


class BagOfWords:
    """Turns short reviews into sparse token-count vectors over a learned vocabulary."""

    def __init__(self, min_df: int = 1, stop_words: Optional[Iterable[str]] = None) -> None:
        if min_df < 1:
            raise ValueError("min_df must be at least 1")
        self._min_df = min_df
        self._stop_words = frozenset(DEFAULT_STOP_WORDS if stop_words is None else stop_words)
        self._vocabulary: List[str] = []
        self._df: Counter = Counter()

    def _clean(self, text: str) -> List[str]:
        """Lower-case, squeeze runs of 3+ identical characters to 2, map every digit run to '0',
        keep each '!' as its own token, drop other punctuation and this bag's stop words."""
        text = _ELONGATED.sub(r"\1\1", text.lower())
        text = _DIGITS.sub("0", text)
        return [token for token in _PIECES.findall(text) if token not in self._stop_words]

    def fit(self, documents: Iterable[str]) -> "BagOfWords":
        """Learn the vocabulary: cleaned tokens found in at least min_df documents, sorted."""
        df: Counter = Counter()
        for document in documents:
            df.update(set(self._clean(document)))
        self._df = df
        self._vocabulary = sorted(token for token, count in df.items() if count >= self._min_df)
        return self

    def __len__(self) -> int:
        return len(self._vocabulary)

    def columns(self) -> List[str]:
        """Return a copy of the vocabulary in column order."""
        return list(self._vocabulary)

    def vectorize(self, text: str, binary: bool = False) -> SparseVector:
        """
        Turns one text into a sparse bag-of-words vector over the fitted vocabulary. The text is cleaned exactly the way the training documents were cleaned during fitting, and every resulting token is mapped to its column, which is the token's position in the fitted vocabulary; tokens outside the vocabulary are ignored. A column's value is the number of times its token occurs, or 1 when binary is true. Columns whose token does not occur are left out, so a text without any known token gives an empty list.

        Input-Output Arguments
        :param self: BagOfWords. An instance of the BagOfWords class that holds the fitted vocabulary and the cleaning rules.
        :param text: str. The raw text to vectorize.
        :param binary: bool, optional. Whether to record presence (1) instead of counts. Defaults to False.
        :return: List[Tuple[int, int]]. (column, value) pairs sorted by column.
        """
        counts: Counter = Counter()
        for token in self._clean(text):
            column = bisect_left(self._vocabulary, token)
            if column < len(self._vocabulary) and self._vocabulary[column] == token:
                counts[column] += 1
        if binary:
            return [(column, 1) for column in sorted(counts)]
        return sorted(counts.items())

    def vectorize_all(self, texts: Iterable[str], binary: bool = False) -> List[SparseVector]:
        """Vectorize several texts against the same vocabulary."""
        return [self.vectorize(text, binary=binary) for text in texts]

    def densify(self, vector: SparseVector) -> List[int]:
        """Expand a sparse vector into a full list with one slot per column."""
        dense = [0] * len(self._vocabulary)
        for column, value in vector:
            dense[column] = value
        return dense

    def describe(self, vector: SparseVector) -> Dict[str, int]:
        """Map the columns of a sparse vector back to their tokens."""
        return {self._vocabulary[column]: value for column, value in vector}

    def document_frequency(self, token: str) -> int:
        """Number of training documents that contained the token after cleaning."""
        return self._df.get(token, 0)

    def columns_between(self, low: str, high: str) -> List[str]:
        """Return the vocabulary entries t with low <= t < high, in column order."""
        start = bisect_left(self._vocabulary, low)
        stop = bisect_left(self._vocabulary, high)
        return self._vocabulary[start:stop]
