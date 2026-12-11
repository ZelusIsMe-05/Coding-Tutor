"""Bag-of-words feature extraction."""

import re
from collections import Counter

_WORD = re.compile(r"[a-z]+")
STOPWORDS = frozenset({"a", "an", "and", "is", "of", "the"})


def bag_of_words(text: str) -> Counter:
    """Count lower-cased alphabetic words, skipping a small stop list."""
    return Counter(word for word in _WORD.findall(text.lower()) if word not in STOPWORDS)
