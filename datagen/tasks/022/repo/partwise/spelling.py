"""Spelling normalization used for every lexicon lookup in partwise."""

import unicodedata
from typing import Iterable, List

# German letters that are transliterated instead of losing their diacritic
_TRANSLITERATE = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


def fold(word: str) -> str:
    """Normalize a word for lexicon lookups.

    Lower-cases, writes ä/ö/ü/ß as ae/oe/ue/ss, strips the accent from any other letter
    and drops everything that is not a letter a-z (hyphens, apostrophes, digits, spaces).
    """
    lowered = word.lower().translate(_TRANSLITERATE)
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in decomposed if "a" <= ch <= "z")


def fold_all(words: Iterable[str]) -> List[str]:
    """Fold every word and drop the ones that end up empty."""
    folded = (fold(word) for word in words)
    return [word for word in folded if word]


def is_noun_spelling(word: str) -> bool:
    """True if the raw word starts with a capital letter, as German nouns do."""
    return word[:1].isupper()
