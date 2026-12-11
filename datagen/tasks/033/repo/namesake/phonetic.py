"""A rule-based phonetic key for surnames, tuned for English spellings."""

import re
import unicodedata
from typing import List, Tuple

# (pattern, replacement) pairs, applied in this order to the folded, upper-cased name.
_RULES: List[Tuple[str, str]] = [
    (r"[^A-Z]", ""),             # letters only
    (r"^KN", "N"),
    (r"^WR", "R"),
    (r"PH", "F"),
    (r"CK", "K"),
    (r"SCH", "SK"),
    (r"CH", "K"),
    (r"C(?=[EIY])", "S"),
    (r"[CQ]", "K"),
    (r"X", "KS"),
    (r"Z", "S"),
    (r"DG", "J"),
    (r"TH", "T"),
    (r"(?<=.)[AEIOUYHW]", ""),   # vowels and H, W, Y vanish after the first letter
    (r"(.)\1+", r"\1"),          # runs of one letter collapse
]
_COMPILED = [(re.compile(pattern), replacement) for pattern, replacement in _RULES]


def fold_accents(text: str) -> str:
    """Strip diacritics, so that 'Müller' becomes 'Muller'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def sound_key(name: str) -> str:
    """Phonetic key of a surname, e.g. 'Christoph' and 'Kristof' both give 'KRSTF'.

    Accents are folded, spelling rules rewrite common digraphs (PH->F, CH->K, ...),
    vowels and H, W, Y after the first letter are dropped and doubled letters collapse.
    Returns '' for a name without letters.
    """
    key = fold_accents(name).upper()
    for pattern, replacement in _COMPILED:
        key = pattern.sub(replacement, key)
    return key


def sounds_alike(first: str, second: str) -> bool:
    """True when both names have the same, non-empty phonetic key."""
    key = sound_key(first)
    return bool(key) and key == sound_key(second)
