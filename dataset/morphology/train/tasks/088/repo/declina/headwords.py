"""Parsing of dictionary headwords such as 'rex, regis m 3' or 'puella, -ae f 1'."""

import re
from typing import Dict, Iterable, List

_HEADWORD = re.compile(r"^\s*(\w+),\s*(-?\w+)\s+([mfn])\s+([123])\s*$")

# Nominative singular endings that an abbreviated genitive replaces, per declension class.
_NOMINATIVE_ENDINGS = {"1": ("a",), "2": ("us", "um")}


def _expand_genitive(lemma: str, short: str, declension: str) -> str:
    """Turn an abbreviated genitive such as '-ae' into the full form, e.g. 'puellae'."""
    for ending in _NOMINATIVE_ENDINGS.get(declension, ()):
        if lemma.endswith(ending):
            return lemma[: len(lemma) - len(ending)] + short[1:]
    raise ValueError(f"cannot expand the genitive {short!r} of {lemma!r}")


def parse_headword(line: str) -> Dict[str, str]:
    """Split a headword line into a dict with the keys 'lemma' (nominative singular),
    'genitive' (always written out in full, abbreviations like '-i' are expanded),
    'gender' ('m', 'f' or 'n') and 'class' (the declension number as a string)."""
    match = _HEADWORD.match(line)
    if match is None:
        raise ValueError(f"not a headword line: {line!r}")
    lemma, genitive, gender, declension = match.groups()
    if genitive.startswith("-"):
        genitive = _expand_genitive(lemma, genitive, declension)
    return {"lemma": lemma, "genitive": genitive, "gender": gender, "class": declension}


def read_lexicon(lines: Iterable[str]) -> List[Dict[str, str]]:
    """Parse every headword line, skipping blank lines and '#' comments."""
    return [parse_headword(line) for line in lines
            if line.strip() and not line.lstrip().startswith("#")]
