"""Syllable-based hyphenation used by compositor's line breaker."""

import unicodedata
from bisect import bisect_right
from typing import List, Sequence, Tuple

_INVISIBLE = frozenset("­​‌‍﻿")
_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬆ": "st",
}
_ONSETS = frozenset(
    {"bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gl", "gr", "ph", "pl", "pr", "sh", "th", "tr", "wh"}
)
_VOWELS = frozenset("aeiou")


def clean_word(word: str) -> str:
    """Prepare a word for hyphenation: compose accents (NFC), drop soft hyphens and
    zero-width characters, expand typographic ligatures ('ﬁ' -> 'fi'), turn the curly
    apostrophe into "'" and strip surrounding whitespace. Letter case is kept."""
    composed = unicodedata.normalize("NFC", word)
    kept = "".join(_LIGATURES.get(ch, ch) for ch in composed if ch not in _INVISIBLE)
    return kept.replace("’", "'").strip()


def vowel_mask(word: str) -> List[bool]:
    """Flag the letters of a lower-case word that act as vowels: a, e, i, o, u, and 'y'
    except as the first letter; a final 'e' after a consonant is silent and not a vowel."""
    mask = [ch in _VOWELS or (ch == "y" and i > 0) for i, ch in enumerate(word)]
    if len(word) > 1 and word[-1] == "e" and not mask[-2]:
        mask[-1] = False
    return mask


class Hyphenator:
    """Finds hyphenation points from vowel groups, honouring minimum fragment sizes."""

    def __init__(self, min_left: int = 2, min_right: int = 3) -> None:
        if min_left < 1 or min_right < 1:
            raise ValueError("every fragment must keep at least one letter")
        self.min_left = min_left
        self.min_right = min_right

    def _breaks(self, word: str) -> List[int]:
        """Ascending offsets where an already cleaned word may be hyphenated. Between two
        vowel groups the break goes before a single consonant, otherwise before the last
        consonant of the cluster, or before the last two when they form an onset such as
        'pl', 'tr' or 'th'. Breaks that leave fewer than min_left letters before them or
        min_right letters after them are dropped; words with non-letters get no breaks."""
        lower = word.lower()
        if not lower.replace("'", "").isalpha():
            return []
        groups: List[Tuple[int, int]] = []
        for i, is_vowel in enumerate(vowel_mask(lower)):
            if not is_vowel:
                continue
            if groups and groups[-1][1] == i:
                groups[-1] = (groups[-1][0], i + 1)
            else:
                groups.append((i, i + 1))
        breaks: List[int] = []
        for (_, left_end), (right_start, _) in zip(groups, groups[1:]):
            cut = right_start - 1
            if right_start - left_end >= 2 and lower[right_start - 2:right_start] in _ONSETS:
                cut = right_start - 2
            if self.min_left <= cut <= len(word) - self.min_right:
                breaks.append(cut)
        return breaks

    def syllables(self, word: str) -> List[str]:
        """Split a word into its hyphenation fragments."""
        word = clean_word(word)
        cuts = [0, *self._breaks(word), len(word)]
        return [word[start:end] for start, end in zip(cuts, cuts[1:]) if end > start]

    def split_to_fit(self, word: str, room: int) -> Tuple[str, str]:
        """
        Splits a word so that its first fragment, followed by a hyphen, fits into the room left at the end of a line. The word is first cleaned the way the hyphenator cleans every word, and both returned parts come from the cleaned word. If the whole cleaned word fits into room characters, it is returned as the head with an empty tail. Otherwise the word is cut at the last of its allowed hyphenation points for which the head plus the hyphen is at most room characters long, and the head is returned with the hyphen attached. If no hyphenation point fits, the head is empty and the tail is the whole cleaned word. Raises ValueError if room is negative.

        Input-Output Arguments
        :param self: Hyphenator. The hyphenator, which knows where words may be broken.
        :param word: str. The word as found in the source text.
        :param room: int. The number of character cells left on the current line.
        :return: Tuple[str, str]. The head (the whole word, a fragment ending in a hyphen, or empty) and the tail that moves to the next line.
        """
        if room < 0:
            raise ValueError("room must not be negative")
        word = clean_word(word)
        if len(word) <= room:
            return word, ""
        breaks = self._breaks(word)
        fitting = bisect_right(breaks, room - 1)
        if fitting == 0:
            return "", word
        cut = breaks[fitting - 1]
        return word[:cut] + "-", word[cut:]

    def hyphenate(self, word: str, marker: str = "­") -> str:
        """The cleaned word with marker inserted at every hyphenation point."""
        return marker.join(self.syllables(word))


def fill_line(words: Sequence[str], width: int, hyphenator: Hyphenator) -> Tuple[str, List[str]]:
    """Greedily fill one line of at most width characters. Returns the line and the words
    left for the next lines; the first word that does not fit is hyphenated when possible."""
    line: List[str] = []
    used = 0
    for index, word in enumerate(words):
        gap = 1 if line else 0
        head, tail = hyphenator.split_to_fit(word, max(0, width - used - gap))
        if not tail:
            line.append(head)
            used += gap + len(head)
            continue
        rest = list(words[index + 1:])
        if head:
            line.append(head)
            rest.insert(0, tail)
        elif line:
            rest.insert(0, word)
        else:
            line.append(tail)  # nothing fits on an empty line: let the word overflow
        return " ".join(line), rest
    return " ".join(line), []
