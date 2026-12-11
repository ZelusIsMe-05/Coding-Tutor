"""Comparative and superlative forms of English adjectives."""

from typing import Dict, FrozenSet, Iterable, Tuple

from comparo.phonology import syllables
from comparo.settings import ALWAYS_MORE, SYNTHETIC_LIMIT


class DegreeInflector:
    """Builds comparative and superlative forms, either with a suffix or with more/most."""

    def __init__(self, periphrastic: Iterable[str] = ALWAYS_MORE) -> None:
        self.periphrastic = periphrastic

    @property
    def periphrastic(self) -> FrozenSet[str]:
        """Adjectives that always take more/most, stored trimmed and lower-cased."""
        return self._periphrastic

    @periphrastic.setter
    def periphrastic(self, words: Iterable[str]) -> None:
        self._periphrastic = frozenset(w.strip().lower() for w in words if w.strip())

    def comparative(self, adjective: str) -> str:
        """
        Returns the comparative form of an adjective. The adjective is trimmed and lower-cased first, and an empty adjective raises ValueError. Adjectives that this inflector lists as always taking "more", and adjectives with more syllables than the project allows for suffixed forms, are returned as "more " followed by the adjective; syllables are counted with the project's usual rules. Other adjectives take "-er" with the usual spelling changes: a final "e" only adds "r", a final "y" after a consonant becomes "ier", and a one-syllable adjective that ends in consonant, vowel, consonant doubles its last letter unless that letter is "w", "x" or "y".

        Input-Output Arguments
        :param self: DegreeInflector. The inflector that holds the adjectives that always take "more".
        :param adjective: str. The adjective in its plain form.
        :return: str. The comparative: either one suffixed word or "more" followed by the adjective.
        """
        word = adjective.strip().lower()
        if not word:
            raise ValueError("adjective must not be empty")
        if word in self.periphrastic:
            return f"more {word}"
        count = syllables(word)
        if count > SYNTHETIC_LIMIT:
            return f"more {word}"
        if word.endswith("e"):
            return word + "r"
        vowels = "aeiou"
        if word.endswith("y") and len(word) > 1 and word[-2] not in vowels:
            return word[:-1] + "ier"
        if (count == 1 and len(word) >= 3 and word[-1] not in vowels + "wxy"
                and word[-2] in vowels and word[-3] not in vowels):
            return word + word[-1] + "er"
        return word + "er"

    def superlative(self, adjective: str) -> str:
        """The superlative, derived from the comparative: "more x" gives "most x", "-er" gives "-est"."""
        form = self.comparative(adjective)
        if form.startswith("more "):
            return "most " + form[len("more "):]
        return form[:-2] + "est"

    def table(self, adjectives: Iterable[str]) -> Dict[str, Tuple[str, str]]:
        """Map every adjective to its (comparative, superlative) pair."""
        return {adj: (self.comparative(adj), self.superlative(adj)) for adj in adjectives}
