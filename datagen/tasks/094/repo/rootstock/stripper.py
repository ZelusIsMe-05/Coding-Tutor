"""Measure-guarded suffix stripping with a memo and per-suffix usage statistics."""

import itertools
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from rootstock.letters import letter_classes

# (suffix, replacement, smallest measure the remaining stem must have)
SuffixRule = Tuple[str, str, int]

DEFAULT_RULES: Tuple[SuffixRule, ...] = (
    ("ational", "ate", 1),
    ("fulness", "ful", 1),
    ("iveness", "ive", 1),
    ("ization", "ize", 1),
    ("ement", "", 1),
    ("ness", "", 0),
    ("ies", "y", 0),
    ("ing", "", 1),
    ("ed", "", 1),
    ("ly", "", 1),
    ("es", "", 1),
    ("s", "", 1),
)


def undouble(stem: str) -> str:
    """Drop the last letter of a stem that ends in a doubled consonant other than l, s or z."""
    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiouylsz":
        return stem[:-1]
    return stem


class SuffixStripper:
    """Removes at most one suffix per word, always looking at the longest matching suffix."""

    def __init__(self, rules: Sequence[SuffixRule] = DEFAULT_RULES) -> None:
        # Longest suffix first; rules of equal length keep their given order.
        self._rules: List[SuffixRule] = sorted(rules, key=lambda rule: -len(rule[0]))
        self._memo: Dict[str, str] = {}
        self._usage: Counter = Counter()

    def __len__(self) -> int:
        """Number of distinct words stemmed so far."""
        return len(self._memo)

    def measure(self, stem: str) -> int:
        """Porter's measure m of a stem written as [C](VC)^m[V]: its number of vowel-consonant runs."""
        runs = [letter_class for letter_class, _ in itertools.groupby(letter_classes(stem))]
        if runs and runs[0] == "C":
            runs = runs[1:]
        return len(runs) // 2

    def stem_word(self, word: str) -> str:
        """
        Reduces a word to its stem by removing at most one suffix. The word is lower-cased first, and results are memoized per lower-cased word: a word met before is answered from the memo with no other effect. Otherwise only the longest of the stripper's suffixes that ends the word is considered. It is removed, and replaced by its rule's replacement if there is one, only when the remaining stem has at least the measure that rule demands; a doubled final consonant left behind is reduced the same way as elsewhere in this module. If that rule cannot apply, no shorter suffix is tried and the word stays as it is. Each actual removal from a new word adds one to that suffix's count in the stripper's usage statistics; words left unchanged are memoized too but not counted.

        Input-Output Arguments
        :param self: SuffixStripper. The stripper holding the suffix rules, the memo and the usage statistics.
        :param word: str. The word to stem, in any letter case.
        :return: str. The lower-cased stem, or the lower-cased word itself when no rule applies.
        """
        key = word.lower()
        if key in self._memo:
            return self._memo[key]
        stem = key
        for suffix, replacement, min_measure in self._rules:
            if not key.endswith(suffix):
                continue
            base = key[: len(key) - len(suffix)]
            if self.measure(base) >= min_measure:
                stem = undouble(base + replacement)
                self._usage[suffix] += 1
            break
        self._memo[key] = stem
        return stem

    def stem_all(self, words: Iterable[str]) -> List[str]:
        """Stem every word of a sequence, in order."""
        return [self.stem_word(word) for word in words]

    def usage(self) -> Dict[str, int]:
        """How many distinct words each suffix was removed from, most used first."""
        return dict(self._usage.most_common())

    def conflations(self, words: Iterable[str]) -> Dict[str, List[str]]:
        """Group distinct lower-cased words by stem, keeping only stems shared by two or more words."""
        pairs = sorted((self.stem_word(word), word.lower()) for word in set(words))
        groups: Dict[str, List[str]] = {}
        for stem, members in itertools.groupby(pairs, key=lambda pair: pair[0]):
            distinct = sorted({word for _, word in members})
            if len(distinct) > 1:
                groups[stem] = distinct
        return groups

    def forget(self) -> None:
        """Clear the memo and the usage statistics."""
        self._memo.clear()
        self._usage.clear()
