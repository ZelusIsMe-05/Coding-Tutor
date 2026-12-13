"""Suffix-rule stemming that proposes ranked alternative analyses for a word."""

import heapq
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

VOWELS = frozenset("aeiouy")


@dataclass(frozen=True)
class SuffixRule:
    """Rewrite a word-final suffix into a replacement and label the result with a tag."""

    suffix: str
    replacement: str
    tag: str
    cost: int = 1


def analysis_key(rule: SuffixRule, stem: str) -> Tuple[int, int, str]:
    """Rank an analysis: cheaper rule first, then the longer stripped suffix, then the stem alphabetically."""
    return (rule.cost, -len(rule.suffix), stem)


class SuffixStemmer:
    """Proposes (stem, tag) analyses from suffix rules and a table of irregular forms."""

    def __init__(self, rules: Iterable[SuffixRule] = (), min_stem: int = 2) -> None:
        if min_stem < 1:
            raise ValueError("min_stem must be at least 1")
        self._min_stem = min_stem
        self._by_final: Dict[str, List[SuffixRule]] = {}
        self._exceptions: Dict[str, Tuple[str, str]] = {}
        for rule in rules:
            self.add_rule(rule)

    def add_rule(self, rule: SuffixRule) -> None:
        """Register a rule under the last letter of its suffix."""
        if not rule.suffix:
            raise ValueError("a suffix rule needs a non-empty suffix")
        self._by_final.setdefault(rule.suffix[-1], []).append(rule)

    def add_irregular(self, form: str, lemma: str, tag: str) -> None:
        """Record an irregular form whose (lemma, tag) analysis bypasses the suffix rules."""
        self._exceptions[form.strip().lower()] = (lemma, tag)

    def _matching(self, word: str) -> List[SuffixRule]:
        """Rules whose suffix ends the word and leaves at least one letter in front of it."""
        return [rule for rule in self._by_final.get(word[-1:], [])
                if word.endswith(rule.suffix) and len(word) > len(rule.suffix)]

    def _is_valid_stem(self, stem: str) -> bool:
        """A plausible stem has at least min_stem letters and contains a vowel (y counts)."""
        return len(stem) >= self._min_stem and any(ch in VOWELS for ch in stem)

    def top_parses(self, word: str, k: int = 3) -> List[Tuple[str, str]]:
        """
        Proposes up to k analyses of an inflected word, best first. The word is stripped of surrounding whitespace and lower-cased. A registered irregular form is returned as its only analysis, without trying any suffix rule. Otherwise every registered rule that matches the end of the word is applied (its suffix is replaced by its replacement), analyses whose resulting stem the stemmer does not accept as a plausible stem are dropped, and the remaining analyses are ordered by the module's standard ranking of analyses. A word with no plausible analysis gives an empty list.

        Input-Output Arguments
        :param self: SuffixStemmer. The stemmer that holds the suffix rules, the irregular forms and the minimum stem length.
        :param word: str. The inflected word, possibly with capital letters or surrounding spaces.
        :param k: int, optional. The maximum number of analyses to return. Must be positive, otherwise ValueError is raised. Defaults to 3.
        :return: List[Tuple[str, str]]. (stem, tag) pairs, best first. For an irregular form, the single (lemma, tag) pair it was registered with.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        form = word.strip().lower()
        if form in self._exceptions:
            return [self._exceptions[form]]
        candidates = []
        for rule in self._matching(form):
            stem = form[: len(form) - len(rule.suffix)] + rule.replacement
            if self._is_valid_stem(stem):
                candidates.append((rule, stem))
        best = heapq.nsmallest(k, candidates, key=lambda pair: analysis_key(*pair))
        return [(stem, rule.tag) for rule, stem in best]

    def stem(self, word: str) -> str:
        """Return the best stem for the word, or the folded word when no rule applies."""
        parses = self.top_parses(word, k=1)
        return parses[0][0] if parses else word.strip().lower()

    def stem_all(self, words: Iterable[str]) -> Dict[str, str]:
        """Map every distinct word to its best stem, keeping first-seen order."""
        return {word: self.stem(word) for word in dict.fromkeys(words)}
