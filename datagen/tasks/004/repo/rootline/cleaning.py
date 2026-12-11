"""Token cleaning applied before any morphological analysis."""

import unicodedata
from typing import Dict

_APOSTROPHES = "’ʼ`"
_LIGATURES: Dict[str, str] = {"æ": "ae", "œ": "oe", "ß": "ss"}


def strip_accents(text: str) -> str:
    """Remove combining diacritics after NFKD decomposition ("café" -> "cafe")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def clean_word(token: str) -> str:
    """Reduce a raw token to the bare lower-case a-z form used for stemming.

    Tokens that contain any digit are not words and clean to "". Otherwise accents
    are stripped, ligatures expanded, a trailing possessive ('s, or a lone final
    apostrophe) is dropped, and every remaining non-letter is removed.
    """
    if any(ch.isdigit() for ch in token):
        return ""
    word = strip_accents(token.lower())
    for ligature, expansion in _LIGATURES.items():
        word = word.replace(ligature, expansion)
    for mark in _APOSTROPHES:
        word = word.replace(mark, "'")
    if word.endswith("'s"):
        word = word[:-2]
    word = word.rstrip("'")
    return "".join(ch for ch in word if "a" <= ch <= "z")


def is_word(token: str) -> bool:
    """True if the token survives cleaning."""
    return bool(clean_word(token))
