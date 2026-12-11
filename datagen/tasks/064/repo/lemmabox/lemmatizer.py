"""Rule-based lemmatizer that explores suffix rewrites cheapest-first."""

import heapq
from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

from lemmabox.lexicon import is_lemma
from lemmabox.rules import SUFFIX_RULES

# Irregular forms that no chain of suffix rules can reach, by part of speech.
IRREGULAR: Dict[str, Dict[str, str]] = {
    "noun": {"children": "child", "geese": "goose", "mice": "mouse"},
    "verb": {"ran": "run", "was": "be", "went": "go", "were": "be"},
    "adj": {"best": "good", "better": "good"},
}


class Lemmatizer:
    """Maps inflected words to lemmas and tallies the lemmas it has produced."""

    def __init__(self) -> None:
        self._tally: Counter = Counter()

    def __len__(self) -> int:
        """Number of distinct lemmas produced so far."""
        return len(self._tally)

    def frequent_lemmas(self, n: int = 10) -> List[Tuple[str, int]]:
        """The n lemmas produced most often, as (lemma, count), ties broken alphabetically."""
        return heapq.nsmallest(n, self._tally.items(), key=lambda item: (-item[1], item[0]))

    def find_lemma(self, word: str, pos: str) -> Optional[str]:
        """
        Finds the lemma of an inflected word for a part of speech. The word is lower-cased first. Irregular forms that the module lists for that part of speech are resolved directly. Any other word is rewritten with the project's suffix rules for the part of speech, exploring rewrites cheapest-first and allowing rules to be chained, until a form accepted by the bundled lexicon is reached. The word itself is the first candidate, at no cost, and among equally cheap candidates the alphabetically first form is tried first. Every lemma found is counted once in the lemmatizer's running lemma frequencies; a word that cannot be reduced is not counted. Raises ValueError for a part of speech that has no suffix rules.

        Input-Output Arguments
        :param self: Lemmatizer. The lemmatizer whose running lemma frequencies are updated.
        :param word: str. The inflected word, in any letter case.
        :param pos: str. The part-of-speech tag, such as "noun" or "verb".
        :return: Optional[str]. The lemma, or None if no chain of rules reaches a known form.
        """
        if pos not in SUFFIX_RULES:
            raise ValueError(f"no suffix rules for part of speech {pos!r}")
        word = word.lower()
        lemma = IRREGULAR.get(pos, {}).get(word)
        if lemma is None:
            heap = [(0, word)]
            expanded = set()
            while heap:
                cost, form = heapq.heappop(heap)
                if form in expanded:
                    continue
                expanded.add(form)
                if is_lemma(form, pos):
                    lemma = form
                    break
                for suffix, replacement, rule_cost in SUFFIX_RULES[pos]:
                    if form.endswith(suffix) and len(form) > len(suffix):
                        heapq.heappush(heap, (cost + rule_cost, form[: -len(suffix)] + replacement))
        if lemma is None:
            return None
        self._tally[lemma] += 1
        return lemma

    def lemmatize_all(self, words: Iterable[str], pos: str) -> List[str]:
        """Lemmatize many words of one part of speech; unknown words are kept, lower-cased."""
        return [self.find_lemma(word, pos) or word.lower() for word in words]

    def reset(self) -> None:
        """Forget every lemma counted so far."""
        self._tally.clear()
