"""Distance-weighted word co-occurrence counts gathered with a sliding window."""

import math
from collections import deque
from typing import Dict, Iterable, List, Tuple


class CooccurrenceTable:
    """Symmetric co-occurrence weights between pairs of words."""

    class WindowError(ValueError):
        """Raised when a requested context window cannot pair any two words."""

    def __init__(self) -> None:
        self._weights: Dict[Tuple[str, str], float] = {}

    @staticmethod
    def _key(a: str, b: str) -> Tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def _bump(self, a: str, b: str, weight: float) -> None:
        """Add weight to the unordered pair {a, b}, stored under its alphabetical key."""
        key = self._key(a, b)
        self._weights[key] = self._weights.get(key, 0.0) + weight

    def weight(self, a: str, b: str) -> float:
        """Accumulated weight between two words, in either order; 0.0 if never paired."""
        return self._weights.get(self._key(a, b), 0.0)

    def scan(self, tokens: Iterable[str], window: int = 2) -> int:
        """
        Slides a context window over a token stream and records a co-occurrence between every token and each of the up to `window` tokens that precede it. A pair at distance d (1 for adjacent tokens) adds 1/d to the symmetric weight of the two words, so later scans accumulate on top of earlier ones. A token is never paired with an identical word, but such a word still occupies its place in the window. The stream is read once, so generators are accepted. A window smaller than 1 is rejected with the table's own window error before anything is recorded.

        Input-Output Arguments
        :param self: CooccurrenceTable. The table that accumulates the weights.
        :param tokens: Iterable[str]. The token stream, in reading order.
        :param window: int, optional. How many preceding tokens each token is paired with. Defaults to 2.
        :return: int. The number of pairs recorded during this scan.
        """
        if window < 1:
            raise self.WindowError(f"window must be at least 1, got {window}")
        recent: deque = deque(maxlen=window)
        recorded = 0
        for token in tokens:
            for distance, previous in enumerate(reversed(recent), start=1):
                if previous != token:
                    self._bump(previous, token, 1.0 / distance)
                    recorded += 1
            recent.append(token)
        return recorded

    def partners(self, word: str, k: int = 5) -> List[Tuple[str, float]]:
        """The k words with the largest weight to `word`, heaviest first, ties alphabetical."""
        found = [(b if a == word else a, w) for (a, b), w in self._weights.items() if word in (a, b)]
        found.sort(key=lambda item: (-item[1], item[0]))
        return found[:k]

    def cosine(self, a: str, b: str) -> float:
        """Cosine similarity of two words' co-occurrence rows; 0.0 if either row is empty."""
        row_a, row_b = dict(self.partners(a, k=len(self._weights))), dict(self.partners(b, k=len(self._weights)))
        dot = sum(w * row_b.get(other, 0.0) for other, w in row_a.items())
        norm = math.sqrt(sum(w * w for w in row_a.values())) * math.sqrt(sum(w * w for w in row_b.values()))
        return dot / norm if norm else 0.0
