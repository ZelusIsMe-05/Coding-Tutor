"""Orthographic approximations of English phonology: vowels and syllable counts."""

from typing import List

from pareword.settings import VOWEL_LETTERS


def is_vowel(word: str, index: int) -> bool:
    """True if the letter at `index` acts as a vowel: a, e, i, o, u, or a 'y' right after a consonant."""
    letter = word[index].lower()
    if letter in VOWEL_LETTERS:
        return True
    return letter == "y" and index > 0 and not is_vowel(word, index - 1)


def count_syllables(word: str) -> int:
    """Count vowel groups as syllables ('y' after a consonant is a vowel). A final silent 'e' is not
    counted when another vowel group precedes it, except in '-le' after a consonant ('table' = 2)."""
    word = word.lower()
    groups = 0
    previous = False
    for index in range(len(word)):
        current = is_vowel(word, index)
        if current and not previous:
            groups += 1
        previous = current
    if groups > 1 and word.endswith("e") and not is_vowel(word, len(word) - 2):
        syllabic_le = word.endswith("le") and len(word) > 2 and not is_vowel(word, len(word) - 3)
        if not syllabic_le:
            groups -= 1
    return groups


def vowel_skeleton(word: str) -> List[str]:
    """Return 'C' or 'V' for every letter of the word, e.g. 'typ' -> ['C', 'V', 'C']."""
    return ["V" if is_vowel(word, index) else "C" for index in range(len(word))]
