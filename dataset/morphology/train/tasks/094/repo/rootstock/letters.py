"""Letter classes used by the stemming rules."""

VOWELS = frozenset("aeiou")


def is_consonant(word: str, i: int) -> bool:
    """True if word[i] acts as a consonant; y counts as a vowel when it follows a consonant."""
    ch = word[i]
    if ch in VOWELS:
        return False
    if ch == "y":
        return i == 0 or not is_consonant(word, i - 1)
    return True


def letter_classes(word: str) -> str:
    """Map each letter of a word to 'C' (consonant) or 'V' (vowel), e.g. 'toy' -> 'CVC'."""
    return "".join("C" if is_consonant(word, i) else "V" for i in range(len(word)))
