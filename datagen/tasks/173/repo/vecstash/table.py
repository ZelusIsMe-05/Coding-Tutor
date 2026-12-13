"""Memory-compact word vector table with one byte per vector component."""

import math
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from vecstash.textformat import iter_vectors


class OutOfVocabulary(KeyError):
    """Raised when a word has no row in the table."""


class QuantizedTable:
    """Word vectors stored as byte codes, plus a corpus frequency per word.

    A component value v is stored as the code ZERO_POINT + round(v / step), clipped to 0..255,
    which needs a quarter of the memory of float32 storage.
    """

    ZERO_POINT = 128

    def __init__(self, dims: int, step: float = 0.01) -> None:
        if dims <= 0:
            raise ValueError("dims must be positive")
        if step <= 0:
            raise ValueError("step must be positive")
        self.dims = dims
        self._step = step
        self._codes: List[bytes] = []
        self._index: Dict[str, int] = {}
        self._counts: Counter = Counter()

    @classmethod
    def from_lines(cls, lines: Iterable[str], step: float = 0.01) -> "QuantizedTable":
        """Build a table from 'word v1 v2 ...' lines; the first vector fixes the dimension."""
        table: Optional[QuantizedTable] = None
        for word, vector in iter_vectors(lines):
            if table is None:
                table = cls(len(vector), step)
            table.add(word, vector)
        if table is None:
            raise ValueError("no vectors found")
        return table

    @staticmethod
    def _key(word: str) -> str:
        """Lookup key of a word: case-folded, with inner whitespace runs joined by '_' ('New York' -> 'new_york')."""
        return "_".join(word.casefold().split())

    def _row(self, word: str) -> int:
        """Row number of a word after normalizing it; raises OutOfVocabulary if it is not stored."""
        key = self._key(word)
        try:
            return self._index[key]
        except KeyError:
            raise OutOfVocabulary(word) from None

    def _quantize(self, vector: Sequence[float]) -> bytes:
        """Encode float components as byte codes around ZERO_POINT, clipped to 0..255."""
        codes = (self.ZERO_POINT + round(value / self._step) for value in vector)
        return bytes(min(255, max(0, code)) for code in codes)

    def _vector(self, row: int) -> List[float]:
        """Decode the byte codes of a row into float components: (code - ZERO_POINT) * step."""
        return [(code - self.ZERO_POINT) * self._step for code in self._codes[row]]

    @staticmethod
    def _cosine(u: Sequence[float], v: Sequence[float]) -> float:
        """Cosine similarity of two vectors; 0.0 when either of them is all zeros."""
        norm = math.sqrt(sum(a * a for a in u)) * math.sqrt(sum(b * b for b in v))
        if norm == 0.0:
            return 0.0
        return sum(a * b for a, b in zip(u, v)) / norm

    def add(self, word: str, vector: Sequence[float], count: int = 1) -> None:
        """Store (or replace) the vector of a word and add count to its corpus frequency."""
        if len(vector) != self.dims:
            raise ValueError(f"expected {self.dims} components, got {len(vector)}")
        key = self._key(word)
        codes = self._quantize(vector)
        if key in self._index:
            self._codes[self._index[key]] = codes
        else:
            self._index[key] = len(self._codes)
            self._codes.append(codes)
        self._counts[key] += count

    def __contains__(self, word: str) -> bool:
        return self._key(word) in self._index

    def __len__(self) -> int:
        return len(self._codes)

    def vector(self, word: str) -> List[float]:
        """Return the decoded vector of a word."""
        return self._vector(self._row(word))

    def rank_substitutes(self, word: str, candidates: Iterable[str]) -> List[Tuple[str, float]]:
        """
        Ranks candidate substitutes for a word by the cosine similarity of their vectors to the word's vector, computed on the decoded real-valued components rather than on the stored codes. The word and the candidates are normalized the same way as every other lookup in the table, and results are reported under their normalized form. Candidates that are not stored, that repeat an earlier candidate after normalization, or that are the word itself are skipped; a vector whose components are all zero has similarity 0.0 with anything. Similarities are rounded to 4 decimal places, and candidates are ordered by rounded similarity, highest first, then by corpus frequency, most frequent first, then alphabetically. An unknown word raises the table's out-of-vocabulary error.

        Input-Output Arguments
        :param self: QuantizedTable. The table that stores the quantized vectors and the word frequencies.
        :param word: str. The word to find substitutes for, in any letter case.
        :param candidates: Iterable[str]. Candidate substitutes, in any letter case.
        :return: List[Tuple[str, float]]. (normalized candidate, rounded similarity) pairs, best first.
        """
        query_key = self._key(word)
        query = self._vector(self._row(word))
        seen = {query_key}
        ranked = []
        for candidate in candidates:
            key = self._key(candidate)
            if key in seen:
                continue
            seen.add(key)
            try:
                row = self._row(key)
            except KeyError:
                continue
            similarity = round(self._cosine(query, self._vector(row)), 4)
            ranked.append((-similarity, -self._counts[key], key))
        ranked.sort()
        return [(key, -neg_similarity) for neg_similarity, _, key in ranked]

    def frequency(self, word: str) -> int:
        """Return the corpus frequency recorded for a word (0 if it is unknown)."""
        return self._counts[self._key(word)]

    def vocabulary(self) -> List[str]:
        """Return the stored lookup keys, most frequent first, then alphabetically."""
        return sorted(self._index, key=lambda key: (-self._counts[key], key))

    def nbytes(self) -> int:
        """Return the number of bytes taken by the stored codes."""
        return sum(len(codes) for codes in self._codes)
