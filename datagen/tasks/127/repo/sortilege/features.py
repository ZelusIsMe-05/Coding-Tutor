"""Bag-of-words features shared by every sortilege model."""

import re
from collections import Counter
from typing import Iterable, List

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+")
STOPWORDS = frozenset({"a", "an", "and", "in", "is", "it", "of", "the", "to"})
BIAS = "*bias*"


def tokens(text: str) -> List[str]:
    """Lower-cased word tokens with punctuation removed; every run of digits becomes '<num>'."""
    return ["<num>" if tok.isdigit() else tok for tok in TOKEN.findall(text.lower())]


def featurize(text: str) -> Counter:
    """Bag of words of a text without stopwords, plus the BIAS feature once.

    A text with no remaining word gives an empty bag, without the bias feature either.
    """
    bag = Counter(tok for tok in tokens(text) if tok not in STOPWORDS)
    if bag:
        bag[BIAS] = 1
    return bag


def vocabulary(texts: Iterable[str]) -> List[str]:
    """Sorted list of every feature seen in the texts, the bias feature excluded."""
    seen = set()
    for text in texts:
        seen.update(featurize(text))
    seen.discard(BIAS)
    return sorted(seen)
