"""Term normalization shared by the indexer and the snippet builder."""

import re
from collections import Counter
from typing import Dict

_WORD = re.compile(r"\w+")
_SUFFIXES = (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""))
_MIN_STEM = 3


def normalize_term(word: str) -> str:
    """Lower-case a word and strip its first matching suffix of ies->y, ing, ed, es, s.

    The suffix is only stripped when at least three letters remain ('uses' -> 'use').
    """
    term = word.lower()
    for suffix, replacement in _SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= _MIN_STEM:
            return term[: -len(suffix)] + replacement
    return term


def term_counts(text: str) -> Dict[str, int]:
    """Count the normalized terms of every word in the text."""
    return dict(Counter(normalize_term(word) for word in _WORD.findall(text)))
