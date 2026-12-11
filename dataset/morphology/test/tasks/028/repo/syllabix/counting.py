"""Orthographic syllable counting for English words."""

import re
from typing import Iterable, List

VOWELS = "aeiouy"
_VOWEL_RUN = re.compile(f"[{VOWELS}]+")


def letters_only(word: str) -> str:
    """Lower-case the word and keep only the letters a-z."""
    return "".join(ch for ch in word.lower() if "a" <= ch <= "z")


def vowel_groups(word: str) -> List[str]:
    """Return the runs of vowel letters ('y' included) of the cleaned word, left to right."""
    return _VOWEL_RUN.findall(letters_only(word))


def count_syllables(word: str) -> int:
    """Count syllables as vowel groups, minus a silent final 'e' ('time' -> 1).

    The final 'e' is kept in a consonant + 'le' ending ('table' -> 2). A token with
    at least one letter has at least one syllable; a token without letters has none.
    """
    cleaned = letters_only(word)
    if not cleaned:
        return 0
    groups = vowel_groups(cleaned)
    count = len(groups)
    if groups and groups[-1] == "e" and cleaned.endswith("e"):
        consonant_le = cleaned.endswith("le") and len(cleaned) > 2 and cleaned[-3] not in VOWELS
        if not consonant_le:
            count -= 1
    return max(count, 1)


def total_syllables(words: Iterable[str]) -> int:
    """Sum the syllable counts of several words."""
    return sum(count_syllables(word) for word in words)
