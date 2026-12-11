"""Group the spelling variants of surnames found in parish registers."""

import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from namesake.phonetic import sound_key, sounds_alike

# Anything that is not a plain ASCII letter: accents, apostrophes, hyphens, spaces.
_MARKS = re.compile(r"[^A-Za-z]")
# Register cells list alternative readings separated by '/', ';' or the word 'or'.
_CELL_SEPARATOR = re.compile(r"\s*(?:/|;|\bor\b)\s*", re.IGNORECASE)
# Transcribers flag an unsure reading with a trailing '?' or '(?)'.
_UNSURE = re.compile(r"\s*\(?\?\)?\s*$")


def split_cell(cell: str) -> List[str]:
    """Split a register cell such as 'Smith / Smyth (?)' into its readings, unsure marks removed."""
    readings = []
    for part in _CELL_SEPARATOR.split(cell):
        part = _UNSURE.sub("", part).strip()
        if part:
            readings.append(part)
    return readings


def is_unsure(reading: str) -> bool:
    """True when the transcriber marked the reading as uncertain."""
    return bool(_UNSURE.search(reading))


def spelling_preference(name: str) -> Tuple[int, int, str]:
    """Sort key for spellings of one surname.

    Fewest characters that are not plain ASCII letters first, then the shortest
    spelling, then alphabetical order ignoring case.
    """
    return (len(_MARKS.findall(name)), len(name), name.casefold())


def display_spelling(spellings: Iterable[str]) -> str:
    """The spelling shown for a group of variants: the first one in preference order."""
    return min(spellings, key=spelling_preference)


def variant_groups(names: Iterable[str], min_size: int = 2) -> List[List[str]]:
    """
    Groups surname spellings that sound alike, for example the variants of one family name found across a parish register. Each name is stripped of surrounding whitespace; names that yield no phonetic key (no letters at all) are ignored, and a spelling that occurs several times is kept once. Two spellings belong to the same group when they have the same phonetic key under the project's surname rules. Only groups with at least min_size distinct spellings are returned. Inside a group the spellings are listed in the project's canonical preference order for spellings, so the first one is the spelling used for display; the groups themselves come in the order in which their sound first appears in the input. Raises ValueError if min_size is smaller than 1.

    Input-Output Arguments
    :param names: Iterable[str]. The surnames to group, as transcribed.
    :param min_size: int, optional. The smallest number of distinct spellings a group needs to be reported. Defaults to 2.
    :return: List[List[str]]. The groups of variant spellings, each ordered from the preferred spelling to the least preferred one.
    """
    if min_size < 1:
        raise ValueError("min_size must be at least 1")
    buckets: Dict[str, List[str]] = {}
    for raw in names:
        name = raw.strip()
        key = sound_key(name)
        if not key:
            continue
        bucket = buckets.setdefault(key, [])
        if name not in bucket:
            bucket.append(name)
    return [sorted(bucket, key=spelling_preference)
            for bucket in buckets.values() if len(bucket) >= min_size]


def variant_index(groups: Iterable[List[str]]) -> Dict[str, str]:
    """Map every spelling of every group to the group's display spelling."""
    index: Dict[str, str] = {}
    for group in groups:
        head = display_spelling(group)
        for spelling in group:
            index[spelling] = head
    return index


def count_readings(cells: Iterable[str]) -> Counter:
    """Count how often each reading occurs across register cells."""
    counts: Counter = Counter()
    for cell in cells:
        counts.update(split_cell(cell))
    return counts


def same_family(first: str, second: str) -> bool:
    """True when two register cells share at least one pair of readings that sound alike."""
    return any(sounds_alike(a, b) for a in split_cell(first) for b in split_cell(second))
