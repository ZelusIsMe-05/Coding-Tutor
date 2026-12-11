"""Entity label normalization shared by the span scorers."""

from typing import Dict, Iterable, Set

_SCHEME_PREFIXES = ("B-", "I-", "E-", "S-", "L-", "U-")

LABEL_ALIASES: Dict[str, str] = {
    "PERSON": "PER",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "LOCATION": "LOC",
    "GPE": "LOC",
}


def canonical_label(label: str) -> str:
    """Upper-case a label, drop a BIO/BILOU prefix such as 'B-', and map long names to the short tag set.

    For example 'b-person' -> 'PER', 'GPE' -> 'LOC', 'Organization' -> 'ORG'.
    """
    tag = label.strip().upper()
    if tag[:2] in _SCHEME_PREFIXES:
        tag = tag[2:]
    return LABEL_ALIASES.get(tag, tag)


def label_inventory(labels: Iterable[str]) -> Set[str]:
    """Distinct canonical labels found in a collection of raw labels."""
    return {canonical_label(label) for label in labels}
