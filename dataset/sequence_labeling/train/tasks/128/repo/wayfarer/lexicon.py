"""Word keys used to look words up in emission tables."""

import re

_DIGIT = re.compile(r"\d")


def word_key(word: str) -> str:
    """Lower-case a word and replace every digit with '0', so '1999' and '2024' share a key."""
    return _DIGIT.sub("0", word.lower())


def is_punctuation(word: str) -> bool:
    """True when the word contains no letter and no digit."""
    return not any(ch.isalnum() for ch in word)
