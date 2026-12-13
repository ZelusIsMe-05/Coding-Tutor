"""Weights of morphological readings.

A paradigm cell's weight estimates how often a surface form is used in that cell.
It is built from per-feature priors measured on the project's reference corpus.
"""

from typing import Dict, List

SLOT_SEPARATOR = "."

FEATURE_PRIORS: Dict[str, float] = {
    # parts of speech
    "N": 1.0, "V": 1.0, "ADJ": 1.0,
    # number
    "SG": 1.0, "PL": 0.6, "DU": 0.1,
    # case
    "NOM": 1.0, "ACC": 0.8, "GEN": 0.5, "DAT": 0.4, "ABL": 0.3, "INS": 0.25, "LOC": 0.25,
    "VOC": 0.1,
    # tense and person
    "PRS": 1.0, "PST": 0.8, "FUT": 0.5, "1": 0.7, "2": 0.5, "3": 1.0,
}


class UnknownFeature(LookupError):
    """A slot uses a grammatical feature that has no prior."""


def slot_features(slot: str) -> List[str]:
    """Split a slot name such as 'N.PL.GEN' into its upper-cased features."""
    return [part.strip().upper() for part in slot.split(SLOT_SEPARATOR) if part.strip()]


def slot_weight(slot: str, shared: int = 1) -> float:
    """Weight of one paradigm cell.

    The product of the priors of the slot's features, divided by `shared` (how many
    cells of the same paradigm have this surface form), rounded to 4 decimals.
    Raises UnknownFeature for a feature without a prior.
    """
    if shared < 1:
        raise ValueError("shared must be at least 1")
    weight = 1.0
    for feature in slot_features(slot):
        if feature not in FEATURE_PRIORS:
            raise UnknownFeature(feature)
        weight *= FEATURE_PRIORS[feature]
    return round(weight / shared, 4)


def describe_slot(slot: str) -> str:
    """Human-readable slot name, e.g. 'N.PL.GEN' -> 'n pl gen'."""
    return " ".join(feature.lower() for feature in slot_features(slot))
