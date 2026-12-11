"""Suffix-stripping stemmer with an irregular-form table and English spelling repair."""

from collections import defaultdict
from typing import DefaultDict, Dict, Iterable, List, Mapping, NamedTuple, Optional, Set

from pareword.phonology import count_syllables, is_vowel
from pareword.settings import MAX_WORD_LETTERS, MIN_STEM_LETTERS


class SuffixRule(NamedTuple):
    """Replace `suffix` by `replacement`; `repair` asks for undoubling / silent-e repair afterwards."""

    suffix: str
    replacement: str
    repair: bool


DEFAULT_RULES = (
    SuffixRule("sses", "ss", False),
    SuffixRule("shes", "sh", False),
    SuffixRule("ches", "ch", False),
    SuffixRule("xes", "x", False),
    SuffixRule("ies", "y", False),
    SuffixRule("ied", "y", False),
    SuffixRule("ing", "", True),
    SuffixRule("ed", "", True),
    SuffixRule("ss", "ss", False),
    SuffixRule("us", "us", False),
    SuffixRule("is", "is", False),
    SuffixRule("s", "", False),
)

DEFAULT_IRREGULAR: Dict[str, str] = {
    "went": "go", "gone": "go", "was": "be", "were": "be", "ran": "run", "ate": "eat",
    "children": "child", "mice": "mouse", "feet": "foot", "geese": "goose",
    "better": "good", "best": "good",
}


class RuleStemmer:
    """Reduces English word forms to base forms with ordered suffix rules and an irregular table."""

    def __init__(self, rules: Iterable[SuffixRule] = DEFAULT_RULES,
                 extra_irregular: Optional[Mapping[str, str]] = None,
                 keep_double: str = "flsz") -> None:
        self._rules: List[SuffixRule] = sorted(rules, key=lambda rule: len(rule.suffix), reverse=True)
        self._irregular: Dict[str, str] = dict(DEFAULT_IRREGULAR)
        for form, base in (extra_irregular or {}).items():
            self._irregular[form.lower()] = base.lower()
        self._keep_double = frozenset(keep_double)
        self._soft_finals = frozenset("wxy")

    def _undouble(self, stem: str) -> str:
        """Drop the last letter of a stem that ends in a doubled consonant right after a consonant + vowel
        ('hopp' -> 'hop'). Consonants the stemmer keeps doubled (f, l, s, z by default: 'stuff', 'fall')
        and doubles without a consonant + vowel before them ('add') are left alone."""
        if len(stem) < 4:
            return stem
        last = stem[-1]
        if stem[-2] != last or last in self._keep_double or is_vowel(stem, len(stem) - 1):
            return stem
        if is_vowel(stem, len(stem) - 3) and not is_vowel(stem, len(stem) - 4):
            return stem[:-1]
        return stem

    def _ends_cvc(self, stem: str) -> bool:
        """True if the stem ends consonant-vowel-consonant and its last letter is not w, x or y."""
        if len(stem) < 3 or stem[-1] in self._soft_finals:
            return False
        end = len(stem)
        return not is_vowel(stem, end - 3) and is_vowel(stem, end - 2) and not is_vowel(stem, end - 1)

    def add_irregular(self, form: str, base: str) -> None:
        """Teach the stemmer one more irregular form."""
        self._irregular[form.lower()] = base.lower()

    def base_form(self, word: str) -> str:
        """
        Reduces an inflected word form to its base form, case-insensitively. Irregular forms known to the stemmer map directly to their base form, even when that base form is very short. Otherwise the stemmer's suffix rules are tried from the longest suffix to the shortest. A rule whose suffix ends the word yields a stem: the word without the suffix, plus the rule's replacement. When that stem is shorter than the project's minimum stem length, the rule is skipped and the next matching rule is tried; the first rule that is not skipped decides the result. For rules that call for spelling repair (the -ed and -ing rules by default), a doubled final consonant is reduced to one letter wherever the stemmer allows it; if nothing was undoubled, a stem of exactly one syllable that ends consonant-vowel-consonant gets its silent 'e' back. A word that no rule applies to is returned lower-cased.

        Input-Output Arguments
        :param self: RuleStemmer. An instance of the RuleStemmer class that holds the suffix rules, the irregular forms and the spelling-repair settings.
        :param word: str. The inflected word form, in any letter case.
        :return: str. The lower-cased base form.
        """
        word = word.lower()
        if word in self._irregular:
            return self._irregular[word]
        for rule in self._rules:
            if not word.endswith(rule.suffix):
                continue
            stem = word[: len(word) - len(rule.suffix)] + rule.replacement
            if len(stem) < MIN_STEM_LETTERS:
                continue
            if not rule.repair:
                return stem
            undoubled = self._undouble(stem)
            if undoubled != stem:
                return undoubled
            if count_syllables(stem) == 1 and self._ends_cvc(stem):
                return stem + "e"
            return stem
        return word

    def stem_all(self, words: Iterable[str]) -> List[str]:
        """Base forms of many words; overly long tokens are only lower-cased."""
        return [word.lower() if len(word) > MAX_WORD_LETTERS else self.base_form(word) for word in words]

    def conflate(self, words: Iterable[str]) -> Dict[str, List[str]]:
        """Group the distinct lower-cased words by base form; keys and groups are sorted."""
        groups: DefaultDict[str, Set[str]] = defaultdict(set)
        for word in words:
            groups[self.base_form(word)].add(word.lower())
        return {base: sorted(forms) for base, forms in sorted(groups.items())}
