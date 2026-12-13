"""Text helpers shared by every analogon module."""

import re
from typing import List

_SEPARATORS = re.compile(r"[\s\-_/]+")
_EDGE_PUNCTUATION = ".,;:!?\"'()[]{}"


def normalize(word: str) -> str:
    """Lower-case a word, turn curly apostrophes into straight ones and strip punctuation at both ends."""
    return word.replace("’", "'").lower().strip(_EDGE_PUNCTUATION)


def split_phrase(phrase: str) -> List[str]:
    """Split a phrase on whitespace, hyphens, underscores and slashes, dropping empty parts."""
    return [part for part in _SEPARATORS.split(phrase) if part]
