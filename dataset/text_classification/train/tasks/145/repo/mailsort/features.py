"""Bag-of-words feature extraction for mail bodies."""

import re
from collections import Counter
from typing import List

_TOKEN = re.compile(r"[a-z0-9']+")

STOPWORDS = frozenset({"a", "an", "and", "the", "to", "of", "is", "in", "for", "on"})


def tokenize(text: str) -> List[str]:
    """Lower-case the text and return its alphanumeric tokens (apostrophes kept)."""
    return _TOKEN.findall(text.lower())


def bag_of_words(text: str) -> Counter:
    """Count the tokens of a text, leaving out stop words."""
    return Counter(tok for tok in tokenize(text) if tok not in STOPWORDS)
