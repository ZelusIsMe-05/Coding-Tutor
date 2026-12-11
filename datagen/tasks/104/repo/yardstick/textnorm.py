"""Transcript normalization shared by every yardstick scorer."""

import re
from typing import List

FILLERS = frozenset({"uh", "um", "erm", "hmm"})
_NOT_SCORED = re.compile(r"[^\w\s']")


def normalize_transcript(text: str) -> str:
    """Lower-case, split hyphenated words, strip punctuation except apostrophes, and drop
    hesitation fillers ("uh", "um", "erm", "hmm"). Words end up separated by single spaces.
    """
    lowered = text.lower().replace("-", " ")
    cleaned = _NOT_SCORED.sub(" ", lowered)
    return " ".join(word for word in cleaned.split() if word not in FILLERS)


def char_units(text: str) -> List[str]:
    """Character-level scoring units: only the letters and digits; spaces and apostrophes are not scored."""
    return [ch for ch in text if ch.isalnum()]
