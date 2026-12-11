"""Tokenization applied to documents before they enter an index."""

import re
from typing import List

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = frozenset({"a", "an", "and", "at", "for", "in", "is", "of", "on", "the", "to"})


def terms_of(text: str) -> List[str]:
    """Lower-case the text and return its word tokens in order, stopwords removed."""
    return [word for word in _WORD.findall(text.lower()) if word not in STOPWORDS]
