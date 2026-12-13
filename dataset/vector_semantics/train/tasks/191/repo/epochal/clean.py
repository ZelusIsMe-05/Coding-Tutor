"""Token cleaning rules shared by every epochal counter and index."""

import re
from typing import Iterable, Set

URL_TOKEN = "<url>"

_URL = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)
_EDGES = re.compile(r"^[\W_]+|[\W_]+$")
_ELONGATED = re.compile(r"(\w)\1{2,}")
_DIGITS = re.compile(r"\d+")


def normalize_token(raw: str) -> str:
    """Clean one whitespace-delimited token the way every epochal table stores words.

    Links become '<url>'. Other tokens are lower-cased, trimmed of punctuation at both
    ends, a character repeated three or more times is squeezed to two ('soooo' -> 'soo'),
    and each digit run becomes '#'. Returns '' when no letter is left.
    """
    token = raw.strip()
    if _URL.match(token):
        return URL_TOKEN
    token = _EDGES.sub("", token.lower())
    token = _ELONGATED.sub(r"\1\1", token)
    token = _DIGITS.sub("#", token)
    if not any(ch.isalpha() for ch in token):
        return ""
    return token


def vocabulary(texts: Iterable[str]) -> Set[str]:
    """Every distinct cleaned word in the texts."""
    words = set()
    for text in texts:
        for raw in text.split():
            word = normalize_token(raw)
            if word:
                words.add(word)
    return words
