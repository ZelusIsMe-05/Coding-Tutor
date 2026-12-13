"""Tokenization and bag-of-words features for hopper."""

import re
from collections import Counter
from typing import List

STOP_WORDS = frozenset({
    "a", "an", "and", "are", "for", "in", "is", "of", "on", "or", "the", "to", "with",
})

_WORD_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    """Lower-case the text and return its alphanumeric runs, without stop words."""
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in STOP_WORDS]


def bag_of_words(text: str) -> Counter:
    """Count every token of the text, as produced by tokenize."""
    return Counter(tokenize(text))
