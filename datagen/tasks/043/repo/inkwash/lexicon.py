"""Word-frequency lexicon and the weighting used to repair words broken across lines."""

import math
import re
from collections import Counter
from typing import Iterable

# Letters only; hyphenated compounds such as "well-known" count as one word.
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")

CAPITAL_TAIL_PENALTY = 1.5


class Lexicon:
    """Case-insensitive word counts gathered from reference texts."""

    def __init__(self) -> None:
        self._counts: Counter = Counter()

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "Lexicon":
        """Count every word of the given texts."""
        lexicon = cls()
        for text in texts:
            lexicon.add(_WORD.findall(text))
        return lexicon

    def add(self, words: Iterable[str]) -> None:
        """Add words to the counts, ignoring case."""
        for word in words:
            self._counts[word.lower()] += 1

    def count(self, word: str) -> int:
        """Return how often the word was seen, ignoring case; 0 if never."""
        return self._counts[word.lower()]

    def __len__(self) -> int:
        return len(self._counts)


def join_weight(head: str, tail: str, lexicon: Lexicon) -> float:
    """Log-odds that a word printed as `head-` / `tail` across a line break is written solid.

    Compares the add-one smoothed lexicon counts of the solid spelling (head + tail) and of the
    hyphenated spelling (head-tail). A tail that starts with a capital letter lowers the weight by
    CAPITAL_TAIL_PENALTY, since such compounds (Anglo-Saxon) usually keep their hyphen.
    Positive weights favour the solid spelling, negative ones the hyphen.
    """
    solid = lexicon.count(head + tail)
    hyphenated = lexicon.count(f"{head}-{tail}")
    weight = math.log((solid + 1) / (hyphenated + 1))
    if tail[:1].isupper():
        weight -= CAPITAL_TAIL_PENALTY
    return weight
