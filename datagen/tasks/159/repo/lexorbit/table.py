"""Word-vector table whose keys follow the project's lookup normalization."""

import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

Vector = Tuple[float, ...]


@dataclass
class EmbeddingTable:
    """Word vectors of one fixed dimension, stored under normalized lookup keys."""

    dim: int
    vectors: Dict[str, Vector] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        raw, self.vectors = self.vectors, {}
        for word, vector in raw.items():
            self.add(word, vector)

    @classmethod
    def from_rows(cls, rows: Iterable[Tuple[str, Sequence[float]]]) -> "EmbeddingTable":
        """Build a table from (word, vector) rows; the dimension comes from the first row."""
        rows = list(rows)
        if not rows:
            raise ValueError("cannot infer the dimension of an empty table")
        table = cls(dim=len(rows[0][1]))
        for word, vector in rows:
            table.add(word, vector)
        return table

    def _key(self, word: str) -> str:
        """Lookup key used for every stored and queried word.

        Trimmed and lower-cased; each run of spaces, hyphens or underscores becomes a
        single '_', and every digit becomes '#' (so 'Covid-19' -> 'covid_##').
        """
        key = re.sub(r"[\s_\-]+", "_", word.strip().lower())
        return re.sub(r"[0-9]", "#", key)

    def add(self, word: str, vector: Sequence[float]) -> None:
        """Store a vector under the word's key, replacing any earlier one."""
        if len(vector) != self.dim:
            raise ValueError(f"expected {self.dim} components, got {len(vector)}")
        self.vectors[self._key(word)] = tuple(float(x) for x in vector)

    def cohesion(self, words: Sequence[str]) -> float:
        """
        Measures how semantically tight a group of words is: the mean cosine similarity over all unordered pairs of distinct words in the group. Words are looked up with the table's own key normalization, so spelling variants of one entry count as one word and are used once; words missing from the table are ignored. A pair that involves an all-zero vector has similarity 0. Raises ValueError when fewer than two distinct known words remain.

        Input-Output Arguments
        :param self: EmbeddingTable. The table that holds the word vectors.
        :param words: Sequence[str]. The words of the group, in any casing or spelling variant.
        :return: float. The mean pairwise cosine similarity of the known words.
        """
        keys: List[str] = []
        for word in words:
            key = self._key(word)
            if key in self.vectors and key not in keys:
                keys.append(key)
        if len(keys) < 2:
            raise ValueError("cohesion needs at least two distinct known words")
        norms = {key: math.sqrt(sum(x * x for x in self.vectors[key])) for key in keys}
        total, pairs = 0.0, 0
        for a, b in itertools.combinations(keys, 2):
            if norms[a] == 0.0 or norms[b] == 0.0:
                similarity = 0.0
            else:
                dot = sum(x * y for x, y in zip(self.vectors[a], self.vectors[b]))
                similarity = dot / (norms[a] * norms[b])
            total += similarity
            pairs += 1
        return total / pairs

    def __contains__(self, word: str) -> bool:
        return self._key(word) in self.vectors

    def __len__(self) -> int:
        return len(self.vectors)
