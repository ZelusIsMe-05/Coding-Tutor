"""Word vector space with cosine neighbour search, analogies and JSON snapshots."""

import json
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from firthian.cooccur import CooccurrenceCounts, ppmi_rows

SNAPSHOT_KIND = "firthian.space"


class SemanticSpace:
    """Dense word vectors of one shared length, compared by cosine similarity."""

    def __init__(self) -> None:
        self._vectors: Dict[str, Tuple[float, ...]] = {}
        self._norms: Dict[str, float] = {}
        self._dim: Optional[int] = None

    @classmethod
    def from_counts(cls, counts: CooccurrenceCounts) -> "SemanticSpace":
        """Build a space from the PPMI rows of a co-occurrence table, skipping all-zero rows."""
        space = cls()
        for word, row in ppmi_rows(counts).items():
            if any(row):
                space.add(word, row)
        return space

    def __contains__(self, word: str) -> bool:
        return word in self._vectors

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def words(self) -> List[str]:
        """Known words in alphabetical order."""
        return sorted(self._vectors)

    def add(self, word: str, vector: Sequence[float]) -> None:
        """Store or replace the vector of a word; lengths must match and zero vectors are refused."""
        values = tuple(float(x) for x in vector)
        if self._dim is None:
            self._dim = len(values)
        elif len(values) != self._dim:
            raise ValueError(f"expected {self._dim} components, got {len(values)}")
        norm = math.sqrt(sum(x * x for x in values))
        if norm == 0.0:
            raise ValueError(f"the vector of {word!r} is all zeros")
        self._vectors[word] = values
        self._norms[word] = norm

    def similarity(self, first: str, second: str) -> float:
        """Cosine similarity of two known words."""
        a, b = self._vectors[first], self._vectors[second]
        dot = sum(x * y for x, y in zip(a, b))
        return dot / (self._norms[first] * self._norms[second])

    def nearest(self, word: str, k: int = 5) -> List[Tuple[str, float]]:
        """Up to k other words with their cosine similarity to word, best first, ties alphabetical.

        Raises KeyError if word is not in the space.
        """
        if word not in self._vectors:
            raise KeyError(word)
        scored = [(other, self.similarity(word, other)) for other in self._vectors if other != word]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    @staticmethod
    def _permille(similarity: float) -> int:
        """Express a cosine similarity in whole thousandths, rounding halves upwards (0.0625 -> 63)."""
        return math.floor(similarity * 1000 + 0.5)

    def neighbours_json(self, queries: Iterable[str], k: int = 3) -> str:
        """
        Looks up the nearest neighbours of several query words and reports them as a JSON document. For every distinct query word found in the space, its k most similar other words are listed best first as [word, similarity] pairs, ranked exactly like the space's own neighbour search. Similarities are written as integers in the project's similarity reporting units rather than as raw cosines. Known query words go under "neighbours", keyed by query word; query words that are not in the space are listed under "missing" in query order. A query that appears several times is reported once. The document is encoded with sorted keys and compact separators (no spaces). A k smaller than 1 raises a ValueError.

        Input-Output Arguments
        :param self: SemanticSpace. The vector space that holds the word vectors.
        :param queries: Iterable[str]. The words whose neighbours are requested, possibly with repeats or unknown words.
        :param k: int, optional. The maximum number of neighbours reported per query word. Defaults to 3.
        :return: str. The JSON document with the members "missing" and "neighbours".
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        neighbours: Dict[str, List[list]] = {}
        missing: List[str] = []
        for query in queries:
            if query in neighbours or query in missing:
                continue
            try:
                ranked = self.nearest(query, k)
            except KeyError:
                missing.append(query)
                continue
            neighbours[query] = [[word, self._permille(score)] for word, score in ranked]
        payload = {"missing": missing, "neighbours": neighbours}
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def analogy(self, a: str, b: str, c: str, k: int = 1) -> List[Tuple[str, float]]:
        """Words d completing a : b :: c : d by 3CosAdd on unit vectors, excluding a, b and c."""
        unit = {w: [x / self._norms[w] for x in v] for w, v in self._vectors.items()}
        goal = [y - x + z for x, y, z in zip(unit[a], unit[b], unit[c])]
        scored = []
        for word, vec in unit.items():
            if word not in (a, b, c):
                scored.append((word, sum(g * x for g, x in zip(goal, vec))))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    def to_json(self) -> str:
        """Snapshot every vector as JSON, words in alphabetical order."""
        rows = [[word, list(self._vectors[word])] for word in self.words]
        return json.dumps({"kind": SNAPSHOT_KIND, "dim": self._dim, "rows": rows})

    @classmethod
    def from_json(cls, payload: str) -> "SemanticSpace":
        """Rebuild a space from a snapshot written by to_json."""
        data = json.loads(payload)
        if data.get("kind") != SNAPSHOT_KIND:
            raise ValueError("not a firthian space snapshot")
        space = cls()
        for word, vector in data["rows"]:
            space.add(word, vector)
        return space
