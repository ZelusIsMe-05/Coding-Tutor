"""Known lemmas and their corpus frequencies."""

from typing import Dict, Iterable, Mapping, Optional


class Lexicon:
    """A set of lemmas, each with the number of times it was seen in a corpus."""

    def __init__(self, counts: Optional[Mapping[str, int]] = None) -> None:
        self._counts: Dict[str, int] = {}
        for lemma, count in (counts or {}).items():
            self.add(lemma, count)

    def add(self, lemma: str, count: int = 1) -> None:
        """Record occurrences of a lemma; lemmas are stored lower-case."""
        if count < 0:
            raise ValueError("count must be non-negative")
        key = lemma.lower()
        self._counts[key] = self._counts.get(key, 0) + count

    def update(self, lemmas: Iterable[str]) -> None:
        """Record one occurrence of every lemma in the iterable."""
        for lemma in lemmas:
            self.add(lemma)

    def frequency(self, lemma: str) -> int:
        """How often a lower-case lemma was seen; 0 if it is unknown."""
        return self._counts.get(lemma, 0)

    def __contains__(self, lemma: str) -> bool:
        return self._counts.get(lemma.lower(), 0) > 0

    def __len__(self) -> int:
        return len(self._counts)
