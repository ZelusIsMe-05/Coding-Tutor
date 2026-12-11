"""Text analysis shared by indexing and querying."""

import re
from typing import List

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "by", "for", "in",
    "is", "of", "on", "or", "the", "to", "with",
})

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def light_stem(word: str) -> str:
    """Strip English plural endings: 'ies' becomes 'y' (words longer than 4), and a final 's'
    is dropped from words longer than 3 unless the word ends in 'ss', 'us' or 'is'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def analyze(text: str) -> List[str]:
    """Lower-case text, split it on every non-alphanumeric character, drop stopwords and
    strip plural endings with light_stem. Order and repeated terms are kept."""
    terms = []
    for raw in _NON_ALNUM.split(text.lower()):
        if raw and raw not in STOPWORDS:
            terms.append(light_stem(raw))
    return terms
