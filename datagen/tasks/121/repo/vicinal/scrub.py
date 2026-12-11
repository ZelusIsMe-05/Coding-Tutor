"""Token cleaning rules shared by every vicinal ingester."""

import re
from typing import Iterable

#: A raw token: letters or digits, optionally joined by inner apostrophes or hyphens,
#: so "well-known" and "dog's" stay whole while surrounding punctuation is left out.
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")

NUMBER_TOKEN = "<num>"
STOP_TOKENS = frozenset({"a", "an", "and", "of", "the", "to"})

_HAS_DIGIT = re.compile(r"\d")
_POSSESSIVE = re.compile(r"'s$")
_ELONGATED = re.compile(r"([a-z])\1{2,}")


def scrub_token(raw: str) -> str:
    """Normalize one raw token, returning "" when the token must be skipped.

    Lower-cases; any token containing a digit becomes "<num>"; a trailing possessive
    "'s" is dropped; a letter repeated three or more times is squeezed to two
    ("sooo" -> "soo"); stop tokens such as "the" or "of" are skipped.
    """
    token = raw.lower()
    if _HAS_DIGIT.search(token):
        return NUMBER_TOKEN
    token = _POSSESSIVE.sub("", token)
    token = _ELONGATED.sub(r"\1\1", token)
    if token in STOP_TOKENS:
        return ""
    return token


def is_number(token: str) -> bool:
    """True for the placeholder that scrub_token uses for numeric tokens."""
    return token == NUMBER_TOKEN


def stop_ratio(raws: Iterable[str]) -> float:
    """Share of raw tokens that scrub_token discards (0.0 for no tokens)."""
    raws = list(raws)
    if not raws:
        return 0.0
    return sum(1 for raw in raws if not scrub_token(raw)) / len(raws)
