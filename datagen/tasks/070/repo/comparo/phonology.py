"""Spelling-based syllable estimates for English words."""

VOWELS = frozenset("aeiou")


def _is_vowel(word: str, i: int) -> bool:
    """A letter counts as a vowel if it is a, e, i, o or u, or a "y" right after a consonant."""
    ch = word[i]
    if ch in VOWELS:
        return True
    return ch == "y" and i > 0 and word[i - 1] not in VOWELS


def syllables(word: str) -> int:
    """Estimate syllables: count groups of consecutive vowels ("y" is a vowel after a
    consonant), minus one for a final silent "e" after a consonant, except in words ending
    in consonant + "le". Never less than 1."""
    word = word.lower()
    count = 0
    previous = False
    for i in range(len(word)):
        current = _is_vowel(word, i)
        if current and not previous:
            count += 1
        previous = current
    ends_in_syllabic_le = len(word) >= 3 and word.endswith("le") and word[-3] not in VOWELS
    if count > 1 and word.endswith("e") and word[-2] not in VOWELS and not ends_in_syllabic_le:
        count -= 1
    return max(count, 1)


def is_monosyllable(word: str) -> bool:
    """True when the word is estimated to have a single syllable."""
    return syllables(word) == 1
