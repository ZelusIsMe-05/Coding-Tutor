"""Bag-of-words feature extraction shared by training and scoring."""

import re
from collections import Counter
from typing import FrozenSet, List

STOP_WORDS: FrozenSet[str] = frozenset({"a", "an", "and", "the", "of", "to", "is", "in", "it", "for"})
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    """Lower-case the text and return its alphanumeric tokens (apostrophes kept), minus stop words."""
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in STOP_WORDS]


def bag_of_words(text: str) -> Counter:
    """Count the tokens of a text as produced by tokenize."""
    return Counter(tokenize(text))
