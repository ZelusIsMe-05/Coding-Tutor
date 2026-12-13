"""A dense word-vector space with additive and multiplicative phrase composition."""

import enum
import math
import string
import unicodedata
from typing import Dict, List, Mapping, Sequence, Tuple


class Composition(enum.Enum):
    """How the vectors of a phrase's words are combined into one phrase vector."""

    SUM = "sum"          # additive model
    MEAN = "mean"        # centroid of the word vectors
    PRODUCT = "product"  # element-wise multiplicative model


def normalize_term(token: str) -> str:
    """Fold a raw token onto its vocabulary key.

    Accents are stripped, the token is lower-cased, surrounding punctuation is trimmed, a
    trailing possessive 's is dropped and every digit becomes 0 ("Café's" -> "cafe", "1990s" -> "0000s").
    """
    decomposed = unicodedata.normalize("NFKD", token)
    folded = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    folded = folded.strip(string.punctuation)
    if folded.endswith("'s"):
        folded = folded[:-2]
    return "".join("0" if ch.isdigit() else ch for ch in folded)


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    """Cosine similarity of two equal-length vectors; 0.0 when either vector is all zeros."""
    norm_u = math.sqrt(sum(x * x for x in u))
    norm_v = math.sqrt(sum(x * x for x in v))
    if norm_u == 0.0 or norm_v == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(u, v)) / (norm_u * norm_v)


class WordSpace:
    """Word vectors stored row by row and addressed through normalized vocabulary keys."""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._index: Dict[str, int] = {}
        self._rows: List[List[float]] = []

    @classmethod
    def from_mapping(cls, vectors: Mapping[str, Sequence[float]]) -> "WordSpace":
        """Build a space from a word -> vector mapping; the dimension is taken from the first vector."""
        if not vectors:
            raise ValueError("cannot build a space from no vectors")
        space = cls(len(next(iter(vectors.values()))))
        for word, vector in vectors.items():
            space.add(word, vector)
        return space

    def add(self, word: str, vector: Sequence[float]) -> None:
        """Store a vector under the normalized form of word; a later vector for the same key replaces it."""
        key = normalize_term(word)
        if not key:
            raise ValueError(f"{word!r} normalizes to an empty key")
        if len(vector) != self.dim:
            raise ValueError(f"expected {self.dim} values, got {len(vector)}")
        row = [float(x) for x in vector]
        if key in self._index:
            self._rows[self._index[key]] = row
        else:
            self._index[key] = len(self._rows)
            self._rows.append(row)

    def __contains__(self, word: str) -> bool:
        return normalize_term(word) in self._index

    def __len__(self) -> int:
        return len(self._rows)

    def words(self) -> List[str]:
        """Vocabulary keys in the order they were first added."""
        return list(self._index)

    def compose(self, phrase: str, mode: Composition = Composition.MEAN) -> List[float]:
        """
        Builds a vector for a multi-word phrase from the vectors of its words. The phrase is split on whitespace and every piece is normalized the same way words are when they are stored in the space; pieces that are not in the space are skipped, and a word that occurs several times counts every time. The vectors of the remaining words are combined according to the composition mode: added up, averaged, or multiplied element-wise. The result is a new list that never shares storage with the space. Raises KeyError when no word of the phrase is in the space (including an empty phrase).

        Input-Output Arguments
        :param self: WordSpace. The space that holds the word vectors.
        :param phrase: str. The raw phrase, possibly with capitals, accents, punctuation or digits.
        :param mode: Composition, optional. How the word vectors are combined. Defaults to Composition.MEAN.
        :return: List[float]. The phrase vector, one value per dimension of the space.
        """
        vectors = []
        for piece in phrase.split():
            key = normalize_term(piece)
            if key in self._index:
                vectors.append(self._rows[self._index[key]])
        if not vectors:
            raise KeyError(f"no word of {phrase!r} is in the space")
        columns = list(zip(*vectors))
        if mode is Composition.PRODUCT:
            return [math.prod(column) for column in columns]
        totals = [sum(column) for column in columns]
        if mode is Composition.MEAN:
            return [total / len(vectors) for total in totals]
        return totals

    def phrase_similarity(self, first: str, second: str, mode: Composition = Composition.MEAN) -> float:
        """Cosine similarity of two composed phrase vectors."""
        return cosine(self.compose(first, mode), self.compose(second, mode))

    def closest_words(self, phrase: str, k: int = 3,
                      mode: Composition = Composition.MEAN) -> List[Tuple[str, float]]:
        """The k vocabulary words most similar to the composed phrase, best first, ties alphabetical."""
        if k <= 0:
            raise ValueError("k must be positive")
        target = self.compose(phrase, mode)
        scored = [(word, cosine(target, self._rows[row])) for word, row in self._index.items()]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]
