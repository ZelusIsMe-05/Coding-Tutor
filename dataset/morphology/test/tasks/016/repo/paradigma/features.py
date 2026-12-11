"""Feature bundles in the UniMorph style used by paradigma tables."""

import re
from typing import Dict, List

# Long or legacy spellings found in older tables, mapped to the canonical tag.
FEATURE_ALIASES: Dict[str, str] = {
    "SING": "SG",
    "PLUR": "PL",
    "PRES": "PRS",
    "PAST": "PST",
    "FUTR": "FUT",
    "1ST": "1",
    "2ND": "2",
    "3RD": "3",
    "PTCP": "V.PTCP",
}

WORD_CLASSES = frozenset({"N", "V", "ADJ", "ADV", "PRO"})

_TAG_SEPARATORS = re.compile(r"[;+]")


def normalize_features(raw: str) -> str:
    """Canonical spelling of a feature bundle: tags split on ';' or '+', upper-cased, legacy
    aliases replaced (PRES -> PRS, SING -> SG, PTCP -> V.PTCP), duplicates dropped, then sorted
    and joined with ';'."""
    tags = set()
    for piece in _TAG_SEPARATORS.split(raw):
        tag = piece.strip().upper()
        if tag:
            tags.add(FEATURE_ALIASES.get(tag, tag))
    return ";".join(sorted(tags))


def split_features(bundle: str) -> List[str]:
    """The individual tags of a bundle, after normalization."""
    normalized = normalize_features(bundle)
    return normalized.split(";") if normalized else []


def word_class(bundle: str) -> str:
    """The word-class tag of a bundle (N, V, ADJ, ...), or '' if it has none."""
    for tag in split_features(bundle):
        if tag in WORD_CLASSES:
            return tag
    return ""
