"""Text analysis shared by indexing and querying: folding, stopwords and light stemming."""

import re
import unicodedata
from typing import Iterator

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "with",
})

# Runs of letters or digits, allowing inner straight apostrophes ("city's").
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def fold(text: str) -> str:
    """Lower-case text and strip accents, so "Café" becomes "cafe"."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def light_stem(word: str) -> str:
    """Drop a possessive "'s", turn a final "ies" into "y" (words over four letters),
    and drop a plural "s" from words over three letters unless they end in "ss" or "us"."""
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us")):
        return word[:-1]
    return word


def analyze(text: str) -> Iterator[str]:
    """Yield the index terms of a text: folded words minus stopwords, each passed through light_stem."""
    for match in _WORD_RE.finditer(fold(text)):
        word = match.group()
        if word not in STOPWORDS:
            yield light_stem(word)
