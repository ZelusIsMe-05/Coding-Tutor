"""Packed float32 word-vector storage with cosine similarity queries."""

import math
import struct
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

from semfield.ranking import neighbour_key

MAGIC = b"SFV1"
_HEADER = struct.Struct("<4sII")  # magic, number of rows, dimension
_WORD_LEN = struct.Struct("<H")  # byte length of one UTF-8 encoded word


class VectorStore:
    """Word vectors packed as little-endian float32 rows in a single byte buffer.

    Rows keep their insertion order, which by convention is descending corpus
    frequency: a lower row number means a more frequent word.
    """

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self._layout = struct.Struct(f"<{dim}f")
        self._blob = bytearray()
        self._words: List[str] = []
        self._index: Dict[str, int] = {}
        self._norms: List[float] = []

    @classmethod
    def from_mapping(cls, vectors: Mapping[str, Sequence[float]]) -> "VectorStore":
        """Build a store from a word -> vector mapping, keeping the mapping's order."""
        items = list(vectors.items())
        if not items:
            raise ValueError("cannot infer the dimension of an empty mapping")
        store = cls(len(items[0][1]))
        for word, vector in items:
            store.add(word, vector)
        return store

    @property
    def dim(self) -> int:
        """Number of components per vector."""
        return self._dim

    def __len__(self) -> int:
        return len(self._words)

    def __contains__(self, word: object) -> bool:
        return word in self._index

    def __iter__(self) -> Iterator[str]:
        return iter(self._words)

    def __repr__(self) -> str:
        return f"VectorStore(words={len(self._words)}, dim={self._dim})"

    def add(self, word: str, vector: Sequence[float]) -> int:
        """Append a word's vector as a new row and return its row number."""
        if word in self._index:
            raise ValueError(f"duplicate word {word!r}")
        if len(vector) != self._dim:
            raise ValueError(f"expected {self._dim} components, got {len(vector)}")
        row = len(self._words)
        self._blob += self._layout.pack(*vector)
        self._words.append(word)
        self._index[word] = row
        # The norm is taken over the stored float32 values, not the caller's floats.
        self._norms.append(math.sqrt(sum(x * x for x in self._unpack(row))))
        return row

    def _unpack(self, row: int) -> Tuple[float, ...]:
        """Decode one stored row from the packed buffer (values carry float32 precision)."""
        return self._layout.unpack_from(self._blob, row * self._layout.size)

    def vector(self, word: str) -> Tuple[float, ...]:
        """Return the stored vector of a word; unknown words raise KeyError."""
        return self._unpack(self._index[word])

    def similarity(self, first: str, second: str) -> float:
        """Cosine similarity of two stored words; 0.0 if either vector is all zeros."""
        a, b = self._index[first], self._index[second]
        if self._norms[a] == 0.0 or self._norms[b] == 0.0:
            return 0.0
        dot = sum(x * y for x, y in zip(self._unpack(a), self._unpack(b)))
        return dot / (self._norms[a] * self._norms[b])

    def nearest(self, word: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        Finds the stored words whose vectors are most similar to the vector of a given word, using cosine similarity. The query word itself is never returned and words whose vector is all zeros are skipped; if the query's own vector is all zeros the result is empty. Neighbours are listed most similar first, following the ordering rule that every neighbour query of the package shares (that rule also decides near-ties). Raises KeyError for a word that is not in the store and ValueError when k is smaller than 1.

        Input-Output Arguments
        :param self: VectorStore. The store that holds the packed vectors and the vocabulary.
        :param word: str. The query word.
        :param k: int, optional. The maximum number of neighbours to return. Defaults to 10.
        :return: List[Tuple[str, float]]. Pairs of (neighbour word, cosine similarity), best first.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        row = self._index[word]
        norm = self._norms[row]
        if norm == 0.0:
            return []
        query = self._unpack(row)
        candidates = []
        for other, other_norm in enumerate(self._norms):
            if other == row or other_norm == 0.0:
                continue
            dot = sum(a * b for a, b in zip(query, self._unpack(other)))
            candidates.append((dot / (norm * other_norm), other))
        candidates.sort(key=neighbour_key)
        return [(self._words[other], similarity) for similarity, other in candidates[:k]]

    def centroid(self, words: Iterable[str]) -> Tuple[float, ...]:
        """Component-wise mean of the stored vectors of the given words."""
        rows = [self._index[word] for word in words]
        if not rows:
            raise ValueError("centroid of no words")
        totals = [0.0] * self._dim
        for row in rows:
            for i, value in enumerate(self._unpack(row)):
                totals[i] += value
        return tuple(total / len(rows) for total in totals)

    def subset(self, words: Iterable[str]) -> "VectorStore":
        """A new store with only the given words, kept in this store's row order."""
        wanted = set(words)
        missing = wanted - self._index.keys()
        if missing:
            raise KeyError(f"unknown words: {sorted(missing)}")
        smaller = VectorStore(self._dim)
        for row, word in enumerate(self._words):
            if word in wanted:
                smaller.add(word, self._unpack(row))
        return smaller

    def to_bytes(self) -> bytes:
        """Serialize as a header, then length-prefixed UTF-8 words, then the packed rows."""
        parts = [_HEADER.pack(MAGIC, len(self._words), self._dim)]
        for word in self._words:
            encoded = word.encode("utf-8")
            parts.append(_WORD_LEN.pack(len(encoded)))
            parts.append(encoded)
        parts.append(bytes(self._blob))
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> "VectorStore":
        """Rebuild a store from the output of to_bytes."""
        magic, rows, dim = _HEADER.unpack_from(data, 0)
        if magic != MAGIC:
            raise ValueError("not a semfield vector file")
        offset = _HEADER.size
        words = []
        for _ in range(rows):
            (length,) = _WORD_LEN.unpack_from(data, offset)
            offset += _WORD_LEN.size
            words.append(data[offset:offset + length].decode("utf-8"))
            offset += length
        store = cls(dim)
        packed = data[offset:offset + rows * store._layout.size]
        for word, vector in zip(words, store._layout.iter_unpack(packed)):
            store.add(word, vector)
        return store
