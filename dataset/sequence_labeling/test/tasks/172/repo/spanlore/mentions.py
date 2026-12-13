"""Normalization of entity type codes and mention strings across corpora."""

from typing import Dict, Sequence

# Codes used by older corpora (MUC, OntoNotes), mapped onto the project's PER/LOC/ORG/MISC types.
_LEGACY_CODES: Dict[str, str] = {
    "PERSON": "PER",
    "LOCATION": "LOC",
    "GPE": "LOC",
    "FAC": "LOC",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "NORP": "MISC",
}


def canonical_label(code: str) -> str:
    """Return the project's upper-case entity type for a corpus code.

    Legacy codes such as PERSON, GPE or ORGANIZATION map onto PER, LOC and ORG; other codes are
    only upper-cased.
    """
    key = code.strip().upper()
    return _LEGACY_CODES.get(key, key)


def surface_form(tokens: Sequence[str]) -> str:
    """Join mention tokens into one case-folded string; a standalone '-' token is glued to both neighbours."""
    return " ".join(token.casefold() for token in tokens).replace(" - ", "-")


def is_known_type(code: str) -> bool:
    """Return True if a code maps onto one of the project's four entity types."""
    return canonical_label(code) in {"PER", "LOC", "ORG", "MISC"}
