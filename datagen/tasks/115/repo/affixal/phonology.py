"""Letter-level phonology for affixal: vowel/consonant classes and syllable estimates."""

from typing import List

VOWEL_LETTERS = frozenset("aeiou")


def cv_pattern(word: str) -> str:
    """Map each letter of a lower-case word to 'C' (consonant) or 'V' (vowel).

    a, e, i, o, u are vowels, except a 'u' right after 'q', which is a consonant. 'y' is a
    consonant at the start of a word or after a vowel, and a vowel otherwise. 'w' right
    after a vowel is a vowel (as in 'snow'); every other letter is a consonant.
    """
    marks: List[str] = []
    for i, ch in enumerate(word):
        previous = marks[-1] if marks else ""
        if ch == "u" and i > 0 and word[i - 1] == "q":
            marks.append("C")
        elif ch in VOWEL_LETTERS:
            marks.append("V")
        elif ch == "y":
            marks.append("V" if previous == "C" else "C")
        elif ch == "w":
            marks.append("V" if previous == "V" else "C")
        else:
            marks.append("C")
    return "".join(marks)


def syllable_count(word: str) -> int:
    """Estimate syllables as vowel groups of cv_pattern, not counting a silent final 'e'.

    A final 'le' keeps its syllable ('table'). A non-empty word has at least one syllable.
    """
    word = word.lower()
    if not word:
        return 0
    pattern = cv_pattern(word)
    groups = sum(1 for i, mark in enumerate(pattern)
                 if mark == "V" and (i == 0 or pattern[i - 1] == "C"))
    if word.endswith("e") and pattern.endswith("CV") and not word.endswith("le") and groups > 1:
        groups -= 1
    return max(groups, 1)


def rhyme_part(word: str) -> str:
    """The letters from the last vowel group to the end, e.g. 'ight' for 'night'."""
    word = word.lower()
    pattern = cv_pattern(word)
    end = pattern.rfind("V")
    if end < 0:
        return word
    start = end
    while start > 0 and pattern[start - 1] == "V":
        start -= 1
    return word[start:]
