"""Token analysis shared by indexing and querying, so both sides fold words the same way."""

import re
import unicodedata
from functools import lru_cache
from typing import List

STOPWORDS = frozenset({"a", "an", "and", "at", "for", "in", "of", "on", "or", "the", "to", "with"})

_TOKEN_RE = re.compile(r"[\w'’-]+")
_APOSTROPHES = "'’"
_EDGE_PUNCTUATION = " \t\n.,;:!?\"()[]{}"


@lru_cache(maxsize=8192)
def fold_term(raw: str) -> str:
    """Map a raw token to its index form: strip accents, casefold, drop a trailing possessive 's,
    delete apostrophes and hyphens, and return '' for stop words or when nothing is left."""
    text = unicodedata.normalize("NFKD", raw)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = text.strip(_EDGE_PUNCTUATION)
    if len(text) > 2 and text[-2] in _APOSTROPHES and text[-1] == "s":
        text = text[:-2]
    text = "".join(ch for ch in text if ch not in _APOSTROPHES and ch != "-")
    return "" if text in STOPWORDS else text


def raw_tokens(text: str) -> List[str]:
    """Split text into raw word tokens (letters, digits, inner apostrophes and hyphens)."""
    return _TOKEN_RE.findall(text)


def tokenize(text: str) -> List[str]:
    """Split text into folded index terms, dropping the ones that fold to nothing."""
    folded = (fold_term(token) for token in raw_tokens(text))
    return [term for term in folded if term]
