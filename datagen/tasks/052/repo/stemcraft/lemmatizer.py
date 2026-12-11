"""Rule-based lemmatizer that ranks the competing analyses of a word."""

import heapq
from typing import List, Mapping, Optional, Tuple

from stemcraft.lexicon import Lexicon
from stemcraft.rules import RULES, apply_rule

_DOUBLING = frozenset("bdgmnprt")


def undouble(stem: str) -> str:
    """Undo consonant doubling before a suffix: ``runn`` -> ``run``, ``stopp`` -> ``stop``.

    Only b, d, g, m, n, p, r and t are undoubled, so ``fall`` and ``press`` stay as they are.
    """
    if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] in _DOUBLING:
        return stem[:-1]
    return stem


class Lemmatizer:
    """Maps inflected words to (lemma, tag) analyses whose lemma is in a lexicon."""

    def __init__(self, lexicon: Lexicon) -> None:
        self._lexicon = lexicon

    @classmethod
    def from_counts(cls, counts: Mapping[str, int]) -> "Lemmatizer":
        """Build a lemmatizer over a lexicon with the given lemma frequencies."""
        return cls(Lexicon(counts))

    def best_lemmas(self, word: str, k: int = 3) -> List[Tuple[str, str]]:
        """
        Lists the most plausible analyses of an inflected word as (lemma, tag) pairs. Every inflection rule of the project that matches the lower-cased word proposes a lemma, once as produced by the rule and once with a doubled final consonant undone the way the module does it (as in "running" -> "run"); only lemmas known to the lemmatizer's lexicon are kept. Analyses are ranked by the cost of the rule that produced them (cheapest first), then by the frequency of the lemma in the lexicon (most frequent first), then alphabetically by lemma and tag. At most `k` analyses are returned; a word without any known analysis gives an empty list, and a `k` smaller than 1 raises a ValueError.

        Input-Output Arguments
        :param self: Lemmatizer. An instance of the Lemmatizer class that holds the lexicon of known lemmas.
        :param word: str. The inflected word, in any letter case.
        :param k: int, optional. The maximum number of analyses to return. Defaults to 3.
        :return: List[Tuple[str, str]]. The (lemma, tag) pairs, best first.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        heap: List[Tuple[int, int, str, str]] = []
        for rule in RULES:
            stem = apply_rule(rule, word.lower())
            if stem is None:
                continue
            tag, cost = rule[0], rule[3]
            for lemma in {stem, undouble(stem)}:
                frequency = self._lexicon.frequency(lemma)
                if frequency:
                    heapq.heappush(heap, (cost, -frequency, lemma, tag))
        return [heapq.heappop(heap)[2:] for _ in range(min(k, len(heap)))]

    def lemma(self, word: str) -> Optional[str]:
        """The lemma of the best analysis, or None if the word has no known analysis."""
        best = self.best_lemmas(word, k=1)
        return best[0][0] if best else None

    def tags(self, word: str) -> List[str]:
        """Distinct tags among the word's analyses, best first."""
        seen: List[str] = []
        for _, tag in self.best_lemmas(word, k=2 * len(RULES)):
            if tag not in seen:
                seen.append(tag)
        return seen
