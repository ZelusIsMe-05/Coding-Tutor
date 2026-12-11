"""Bag-distance sieve: a cheap lower bound on edit distance used to prune fuzzy-match candidates."""

from collections import Counter
from typing import Iterable, List, Tuple


class SieveInputError(ValueError):
    """Raised for inputs the sieve refuses; ``code`` is a stable identifier callers can test."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class BagSieve:
    """Discards candidates whose character bags are too far from the query to be close matches."""

    def __init__(self, max_length: int = 32) -> None:
        if max_length < 1:
            raise ValueError("max_length must be at least 1")
        self._max_length = max_length

    def _check_text(self, text: object, where: str) -> None:
        """Raise SieveInputError unless text is a non-blank str of at most max_length characters.

        Codes: 'S01' not a str, 'S02' empty or only whitespace, 'S03' longer than max_length.
        """
        if not isinstance(text, str):
            raise SieveInputError("S01", f"{where} must be a str, not {type(text).__name__}")
        if not text.strip():
            raise SieveInputError("S02", f"{where} is blank")
        if len(text) > self._max_length:
            raise SieveInputError("S03", f"{where} has {len(text)} characters (limit {self._max_length})")

    def within_bag_distance(self, query: str, words: Iterable[str], max_edits: int) -> List[Tuple[str, int]]:
        """
        Keeps the words that might still lie within max_edits edits of the query, using the bag distance as a lower bound of the edit distance: count the characters of the query that the word does not cover (respecting repeated characters), count the characters of the word that the query does not cover, and take the larger of the two counts. Characters are compared exactly as given, so the comparison is case-sensitive and nothing is normalized. The query and then every word are checked the way the sieve checks all of its inputs, before any distance is computed, so a single invalid word rejects the whole call. A negative max_edits raises ValueError. Duplicate words are kept. The result is ordered by bag distance, then alphabetically.

        Input-Output Arguments
        :param self: BagSieve. The sieve, which holds the input rules shared by all of its methods.
        :param query: str. The string the user is looking for.
        :param words: Iterable[str]. Candidate strings to filter.
        :param max_edits: int. The largest edit distance the caller is still willing to accept.
        :return: List[Tuple[str, int]]. (word, bag distance) pairs that survive the sieve, closest first.
        """
        if max_edits < 0:
            raise ValueError("max_edits must be non-negative")
        self._check_text(query, "query")
        words = list(words)
        for position, word in enumerate(words):
            self._check_text(word, f"words[{position}]")
        query_bag = Counter(query)
        kept = []
        for word in words:
            word_bag = Counter(word)
            distance = max(sum((query_bag - word_bag).values()), sum((word_bag - query_bag).values()))
            if distance <= max_edits:
                kept.append((word, distance))
        kept.sort(key=lambda pair: (pair[1], pair[0]))
        return kept

    def admits(self, text: object) -> bool:
        """Return True when text would pass the sieve's input checks."""
        try:
            self._check_text(text, "text")
        except SieveInputError:
            return False
        return True
