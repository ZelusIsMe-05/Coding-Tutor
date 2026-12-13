"""Vocabulary keys: how words and multi-word expressions are stored."""

import re

_JOINERS = re.compile(r"[\s\-_]+")


def fold_word(text: str) -> str:
    """Case-fold a word or phrase and join its parts with single underscores.

    'New York', 'new-york' and ' NEW  york ' all become 'new_york'.
    """
    return _JOINERS.sub("_", text.strip().casefold()).strip("_")


def display_word(key: str) -> str:
    """Turn a stored vocabulary key back into readable text."""
    return key.replace("_", " ")
