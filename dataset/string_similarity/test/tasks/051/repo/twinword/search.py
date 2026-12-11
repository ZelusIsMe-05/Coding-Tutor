"""Fuzzy search over transcribed name registers.

Distances are transcription-aware: letters that are easy to misread in
handwritten registers are cheap to substitute. Inside this module every
distance is an integer number of cost units (see twinword.units); values
handed back to callers are expressed in edits.
"""

import operator
from dataclasses import dataclass
from functools import lru_cache, partial, reduce
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence

from twinword.confusions import is_confusable, substitution_units
from twinword.phonetic import sound_key
from twinword.units import from_units, to_units

_INDEL = to_units(1.0)


@dataclass(frozen=True)
class NameHit:
    """A register name found by a search, with its distance in edits."""

    name: str
    distance: float
    sounds_alike: bool

    def __str__(self) -> str:
        marker = " ~" if self.sounds_alike else ""
        return f"{self.name} ({self.distance:g}){marker}"


class Step(NamedTuple):
    """One column of an alignment between two strings."""

    op: str  # "keep", "confuse", "substitute", "insert" or "delete"
    source: str
    target: str


@lru_cache(maxsize=4096)
def edit_units(source: str, target: str) -> int:
    """Transcription-aware edit distance between two strings, in cost units, ignoring case.

    Insertions and deletions cost one edit; substitutions are priced by
    substitution_units, so commonly confused letters cost a quarter edit.
    """
    a, b = source.casefold(), target.casefold()
    prev = [j * _INDEL for j in range(len(b) + 1)]
    for i in range(1, len(a) + 1):
        cur = [i * _INDEL] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(
                prev[j] + _INDEL,
                cur[j - 1] + _INDEL,
                prev[j - 1] + substitution_units(a[i - 1], b[j - 1]),
            )
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """Similarity in [0, 1]: one minus the distance in edits divided by the longer length."""
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return max(0.0, 1.0 - from_units(edit_units(a, b)) / longest)


def full_name_units(left: str, right: str) -> int:
    """Distance in cost units between two multi-part names.

    Names with as many parts are compared part by part and the part distances
    summed; otherwise the whole strings are compared.
    """
    left_parts, right_parts = left.split(), right.split()
    if len(left_parts) != len(right_parts):
        return edit_units(" ".join(left_parts), " ".join(right_parts))
    return reduce(operator.add, map(edit_units, left_parts, right_parts), 0)


def align(source: str, target: str) -> List[Step]:
    """Cheapest alignment of two strings as a list of steps, ignoring case."""
    a, b = source.casefold(), target.casefold()
    rows, cols = len(a) + 1, len(b) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i * _INDEL
    for j in range(cols):
        table[0][j] = j * _INDEL
    for i in range(1, rows):
        for j in range(1, cols):
            table[i][j] = min(
                table[i - 1][j] + _INDEL,
                table[i][j - 1] + _INDEL,
                table[i - 1][j - 1] + substitution_units(a[i - 1], b[j - 1]),
            )
    steps: List[Step] = []
    i, j = len(a), len(b)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and table[i][j] == table[i - 1][j - 1] + substitution_units(a[i - 1], b[j - 1]):
            x, y = a[i - 1], b[j - 1]
            op = "keep" if x == y else ("confuse" if is_confusable(x, y) else "substitute")
            steps.append(Step(op, x, y))
            i, j = i - 1, j - 1
        elif i > 0 and table[i][j] == table[i - 1][j] + _INDEL:
            steps.append(Step("delete", a[i - 1], ""))
            i -= 1
        else:
            steps.append(Step("insert", "", b[j - 1]))
            j -= 1
    steps.reverse()
    return steps


def explain(source: str, target: str) -> str:
    """Compact description of the cheapest alignment, e.g. ``br[o/a]wn``."""
    parts = []
    for step in align(source, target):
        if step.op == "keep":
            parts.append(step.source)
        elif step.op == "insert":
            parts.append(f"[+{step.target}]")
        elif step.op == "delete":
            parts.append(f"[-{step.source}]")
        else:
            parts.append(f"[{step.source}/{step.target}]")
    return "".join(parts)


def search_names(query: str, register: Iterable[str], max_edits: float = 1.0) -> List[NameHit]:
    """
    Searches a register of transcribed names for the names that are within `max_edits` edits of the query. Distances are measured with the module's transcription-aware edit distance, which ignores case and treats letters that are easily misread in handwriting as cheap substitutions. Each distinct name is reported once, as a hit that gives the name as written in the register, its distance in edits, and whether it sounds like the query according to the project's phonetic key. Hits are ordered by distance, then names that sound like the query before the others, then alphabetically. A negative `max_edits` raises a ValueError; an empty list is returned when no name is close enough.

    Input-Output Arguments
    :param query: str. The name to look for, as typed by the user.
    :param register: Iterable[str]. The names in the register, possibly with repeats.
    :param max_edits: float, optional. The largest distance, in edits, that a hit may have; fractions of an edit are allowed. Defaults to 1.0.
    :return: List[NameHit]. The hits, best first.
    """
    if max_edits < 0:
        raise ValueError("max_edits must be non-negative")
    budget = to_units(max_edits)
    query_key = sound_key(query)
    distance_to = partial(edit_units, query)
    hits = []
    for name in set(register):
        units = distance_to(name)
        if units <= budget:
            hits.append(NameHit(name, from_units(units), sound_key(name) == query_key))
    hits.sort(key=lambda hit: (hit.distance, not hit.sounds_alike, hit.name))
    return hits


def best_match(query: str, register: Iterable[str], max_edits: float = 1.0) -> Optional[NameHit]:
    """The first hit of search_names, or None when no name is close enough."""
    hits = search_names(query, register, max_edits)
    return hits[0] if hits else None


def group_by_sound(names: Iterable[str]) -> Dict[str, List[str]]:
    """Group distinct names by phonetic key; each group is sorted alphabetically."""
    groups: Dict[str, List[str]] = {}
    for name in sorted(set(names)):
        groups.setdefault(sound_key(name), []).append(name)
    return groups


def pair_variants(names: Sequence[str], max_edits: float = 0.5) -> Dict[str, List[str]]:
    """Map each name to the later names that sound alike and are within max_edits of it."""
    budget = to_units(max_edits)
    paired: Dict[str, List[str]] = {}
    for i, name in enumerate(names):
        close = [
            other for other in names[i + 1:]
            if sound_key(other) == sound_key(name) and edit_units(name, other) <= budget
        ]
        if close:
            paired[name] = close
    return paired


def clear_cache() -> None:
    """Forget cached distances, e.g. after editing the confusion table."""
    edit_units.cache_clear()
