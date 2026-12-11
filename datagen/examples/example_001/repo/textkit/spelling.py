"""Keyboard-aware spelling correction built on a word-frequency vocabulary."""

from collections import Counter
from typing import Dict, Iterable, List, Set

from textkit.normalize import fold_case, split_words

_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")


def _build_neighbors() -> Dict[str, Set[str]]:
    """Map every letter to the letters directly left and right of it on a QWERTY row."""
    neighbors: Dict[str, Set[str]] = {}
    for row in _KEYBOARD_ROWS:
        for i, ch in enumerate(row):
            near = set()
            if i > 0:
                near.add(row[i - 1])
            if i < len(row) - 1:
                near.add(row[i + 1])
            neighbors[ch] = near
    return neighbors


_NEIGHBORS = _build_neighbors()


def weighted_edit_distance(source: str, target: str) -> float:
    """Edit distance where replacing a letter with a neighboring key costs 0.5 instead of 1."""
    prev = [float(j) for j in range(len(target) + 1)]
    for i in range(1, len(source) + 1):
        cur = [float(i)] + [0.0] * len(target)
        for j in range(1, len(target) + 1):
            a, b = source[i - 1], target[j - 1]
            if a == b:
                sub = 0.0
            elif b in _NEIGHBORS.get(a, ()):
                sub = 0.5
            else:
                sub = 1.0
            cur[j] = min(prev[j] + 1.0, cur[j - 1] + 1.0, prev[j - 1] + sub)
        prev = cur
    return prev[-1]


class SpellCorrector:
    """Suggests corrections for misspelled words from a frequency vocabulary."""

    def __init__(self, max_distance: float = 2.0) -> None:
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative")
        self._vocab: Counter = Counter()
        self._max_distance = max_distance

    @classmethod
    def from_text(cls, text: str, max_distance: float = 2.0) -> "SpellCorrector":
        """Build a corrector whose vocabulary is every word in the text."""
        corrector = cls(max_distance=max_distance)
        corrector.add_words(split_words(text))
        return corrector

    def add_words(self, words: Iterable[str]) -> None:
        """Add words to the vocabulary, counting repeats."""
        for word in words:
            key = fold_case(word)
            if key:
                self._vocab[key] += 1

    def __contains__(self, word: str) -> bool:
        return fold_case(word) in self._vocab

    def __len__(self) -> int:
        return len(self._vocab)

    def suggest(self, word: str, limit: int = 3) -> List[str]:
        """
        Suggests the most likely corrections for a possibly misspelled word. The word is first normalized the same way the vocabulary was built. If the normalized word is already known, it is returned as the only suggestion. Otherwise, known words that are close enough to it are ranked by a keyboard-aware edit distance, then by how often they occur, then alphabetically.

        Input-Output Arguments
        :param self: SpellCorrector. An instance of the SpellCorrector class that holds the vocabulary and the distance threshold.
        :param word: str. The word typed by the user, possibly with capital letters or punctuation.
        :param limit: int, optional. The maximum number of suggestions to return. Must be positive. Defaults to 3.
        :return: List[str]. The suggested words, best first. Empty if no known word is close enough.
        """
        if limit <= 0:
            raise ValueError("limit must be positive")
        key = fold_case(word)
        if key in self._vocab:
            return [key]
        scored = []
        for candidate, count in self._vocab.items():
            distance = weighted_edit_distance(key, candidate)
            if distance <= self._max_distance:
                scored.append((distance, -count, candidate))
        scored.sort()
        return [candidate for _, _, candidate in scored[:limit]]

    def most_common(self, n: int = 10) -> List[str]:
        """Return the n most frequent words, most frequent first."""
        return [word for word, _ in self._vocab.most_common(n)]
