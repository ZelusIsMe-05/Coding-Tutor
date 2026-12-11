"""Surface-form heuristics for words a lexicon has never seen."""

import re

_NUMBER = re.compile(r"^[+-]?\d[\d.,]*%?$")
_PUNCT = re.compile(r"^[^\w\s]+$")

# Suffix rules for lower-case words, tried in order; the first match wins.
SUFFIX_TAGS = (
    ("ly", "ADV"),
    ("ing", "VERB"),
    ("ed", "VERB"),
    ("ous", "ADJ"),
    ("ful", "ADJ"),
    ("able", "ADJ"),
)


def word_shape(token: str) -> str:
    """Collapse a token to its shape, e.g. 'Paris' -> 'Xx', 'B2B' -> 'XdX', '3,500' -> 'd,d'."""
    shape = []
    for ch in token:
        mark = "X" if ch.isupper() else "x" if ch.isalpha() else "d" if ch.isdigit() else ch
        if not shape or shape[-1] != mark:
            shape.append(mark)
    return "".join(shape)


def guess_tag(token: str) -> str:
    """Guess a UPOS tag from the token's form alone.

    Numbers -> NUM, pure punctuation -> PUNCT, capitalized words -> PROPN, then the
    first matching suffix rule of SUFFIX_TAGS, and NOUN for everything else.
    """
    if _NUMBER.match(token):
        return "NUM"
    if _PUNCT.match(token):
        return "PUNCT"
    if token[:1].isupper():
        return "PROPN"
    lowered = token.lower()
    for suffix, tag in SUFFIX_TAGS:
        if lowered.endswith(suffix):
            return tag
    return "NOUN"
