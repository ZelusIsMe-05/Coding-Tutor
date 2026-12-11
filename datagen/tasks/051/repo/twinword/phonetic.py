"""Phonetic keys for surnames."""

from typing import Dict

_GROUPS = (("bfpv", "1"), ("cgjkqsxz", "2"), ("dt", "3"), ("l", "4"), ("mn", "5"), ("r", "6"))
_CODES: Dict[str, str] = {ch: digit for letters, digit in _GROUPS for ch in letters}
# Spellings whose first letter is silent or pronounced differently.
_ONSETS = (("ph", "f"), ("kn", "n"), ("wr", "r"), ("wh", "w"))


def sound_key(name: str) -> str:
    """Soundex-style key: first letter plus three digit codes, zero padded.

    Unlike classic Soundex, a leading "ph", "kn", "wr" or "wh" is first rewritten
    as it is pronounced ("Wright" is keyed like "Right"). Case and non-letters are ignored.
    """
    letters = "".join(ch for ch in name.casefold() if ch.isalpha())
    if not letters:
        return ""
    for onset, sound in _ONSETS:
        if letters.startswith(onset):
            letters = sound + letters[len(onset):]
            break
    digits = []
    last = _CODES.get(letters[0], "")
    for ch in letters[1:]:
        code = _CODES.get(ch, "")
        if code and code != last:
            digits.append(code)
        if ch not in "hw":
            last = code
    return (letters[0].upper() + "".join(digits) + "000")[:4]


def same_sound(a: str, b: str) -> bool:
    """True if two names share a phonetic key."""
    return sound_key(a) == sound_key(b)
