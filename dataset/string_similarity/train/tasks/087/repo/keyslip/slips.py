"""Diagnosis of single-keystroke typing slips for the noisy-channel error model."""

from __future__ import annotations

import enum
from collections import Counter
from typing import Iterable, Optional, Tuple

from keyslip.errors import UnexplainedTypo


class Slip(enum.Enum):
    """Kind of keystroke slip: OMITTED, INSERTED, DOUBLED, SWAPPED or STRUCK (one wrong letter)."""

    OMITTED = "omitted"
    INSERTED = "inserted"
    DOUBLED = "doubled"
    SWAPPED = "swapped"
    STRUCK = "struck"

    @property
    def changes_length(self) -> bool:
        """True when the slip makes the typed word longer or shorter than intended."""
        return self in (Slip.OMITTED, Slip.INSERTED, Slip.DOUBLED)


def diagnose_slip(intended: str, typed: str) -> Optional[Slip]:
    """
    Works out which single keystroke slip turns the intended word into the typed one, so that the error counts of the spelling corrector can be collected. The possible slips are: a letter left out, a stray extra letter, a stray extra letter that repeats the letter typed just before it (reported as a doubling, not as a plain insertion), two neighbouring letters typed in reverse order, and one letter typed in place of another. Letters are compared exactly, so case matters. Identical words have no slip. If no single slip can produce the typed word, the dedicated exception the package defines for that case is raised.

    Input-Output Arguments
    :param intended: str. The word the writer meant to type.
    :param typed: str. The word that was actually typed.
    :return: Optional[Slip]. The kind of slip, or None when the two words are identical.
    """
    if typed == intended:
        return None
    if len(typed) == len(intended):
        diffs = [i for i, (a, b) in enumerate(zip(intended, typed)) if a != b]
        if len(diffs) == 1:
            return Slip.STRUCK
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            if intended[i] == typed[j] and intended[j] == typed[i]:
                return Slip.SWAPPED
    elif abs(len(typed) - len(intended)) == 1:
        omitted = len(typed) < len(intended)
        longer, shorter = (intended, typed) if omitted else (typed, intended)
        i = 0
        while i < len(shorter) and longer[i] == shorter[i]:
            i += 1
        if longer[i + 1:] == shorter[i:]:
            if omitted:
                return Slip.OMITTED
            if i > 0 and typed[i] == typed[i - 1]:
                return Slip.DOUBLED
            return Slip.INSERTED
    raise UnexplainedTypo(f"{typed!r} is more than one slip away from {intended!r}")


def slip_profile(pairs: Iterable[Tuple[str, str]]) -> Counter:
    """Count the slips in (intended, typed) pairs, skipping exact matches and unexplained typos."""
    profile: Counter = Counter()
    for intended, typed in pairs:
        try:
            slip = diagnose_slip(intended, typed)
        except UnexplainedTypo:
            continue
        if slip is not None:
            profile[slip] += 1
    return profile


def length_change_rate(profile: Counter) -> float:
    """Share of the counted slips that change the word length; 0.0 for an empty profile."""
    total = sum(profile.values())
    if not total:
        return 0.0
    return sum(n for slip, n in profile.items() if slip.changes_length) / total
