"""Word vector store, phrase pooling and similarity search."""

import math
from enum import Enum
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from analogon.errors import DimensionMismatch, NoKnownWords
from analogon.text import normalize, split_phrase

Vector = Tuple[float, ...]


class VectorStore:
    """Word vectors of one fixed dimension, keyed by normalized word."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors: Dict[str, Vector] = {}

    def add(self, word: str, vector: Sequence[float]) -> None:
        """Store a vector under the normalized form of `word`, replacing any older one."""
        if len(vector) != self.dim:
            raise DimensionMismatch(f"expected {self.dim} values, got {len(vector)}")
        self._vectors[normalize(word)] = tuple(float(x) for x in vector)

    def lookup(self, word: str) -> Optional[Tuple[str, Vector]]:
        """Return (normalized word, vector) for a stored word, or None when it is unknown."""
        key = normalize(word)
        vector = self._vectors.get(key)
        return None if vector is None else (key, vector)

    def items(self) -> Iterator[Tuple[str, Vector]]:
        """Yield every (word, vector) pair in alphabetical order of the word."""
        for word in sorted(self._vectors):
            yield word, self._vectors[word]


class Pooling(Enum):
    """How the vectors of a phrase's words are merged into one vector."""

    MEAN = "mean"
    MAX = "max"    # element-wise maximum
    HEAD = "head"  # vector of the last word: English phrases are mostly head-final

    def combine(self, vectors: Sequence[Vector]) -> Vector:
        """Merge a non-empty list of equally long vectors according to this strategy."""
        if self is Pooling.HEAD:
            return tuple(vectors[-1])
        if self is Pooling.MAX:
            return tuple(max(column) for column in zip(*vectors))
        return tuple(sum(column) / len(vectors) for column in zip(*vectors))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0.0 when either of them is all zeros."""
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / norm


def phrase_neighbours(store: VectorStore, phrase: str, k: int = 3,
                      pooling: Pooling = Pooling.MEAN) -> List[Tuple[str, float]]:
    """
    Finds the stored words whose vectors are closest to a multi-word phrase. The phrase is split into words the same way as everywhere else in the project, each word is looked up in the store with the store's own normalization, and words the store does not know are skipped. The vectors of the known words are merged with the chosen pooling strategy, and every other stored word (the phrase's own words are left out) is ranked by cosine similarity to the merged vector, an all-zero vector scoring 0.0. Ties are broken alphabetically. When not a single word of the phrase is known, the project's dedicated error for that situation is raised; a k smaller than 1 raises a ValueError.

    Input-Output Arguments
    :param store: VectorStore. The word vectors to search.
    :param phrase: str. The query phrase, possibly with capitals, punctuation or joined words.
    :param k: int, optional. How many neighbours to return at most. Defaults to 3.
    :param pooling: Pooling, optional. How the phrase's word vectors are merged. Defaults to Pooling.MEAN.
    :return: List[Tuple[str, float]]. Up to k (word, similarity) pairs, most similar first.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    hits = [hit for hit in map(store.lookup, split_phrase(phrase)) if hit is not None]
    if not hits:
        raise NoKnownWords(phrase)
    own = {word for word, _ in hits}
    pooled = pooling.combine([vector for _, vector in hits])
    scored = [(word, cosine(pooled, vector)) for word, vector in store.items() if word not in own]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def phrase_similarity(store: VectorStore, first: Sequence[str], second: Sequence[str]) -> float:
    """Cosine similarity of the mean vectors of two word lists; unknown words are ignored."""
    pooled = []
    for words in (first, second):
        vectors = [hit[1] for hit in map(store.lookup, words) if hit is not None]
        pooled.append(Pooling.MEAN.combine(vectors) if vectors else (0.0,) * store.dim)
    return cosine(pooled[0], pooled[1])
