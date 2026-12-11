"""Entity tag set shared by the readers, exporters and agreement tools."""

from typing import Dict, List, Tuple

#: label -> (short code used in exports, coarse category)
ENTITY_TYPES: Dict[str, Tuple[str, str]] = {
    "person": ("PER", "agent"),
    "organization": ("ORG", "agent"),
    "city": ("LOC", "place"),
    "country": ("LOC", "place"),
    "facility": ("FAC", "place"),
    "date": ("TIM", "time"),
    "duration": ("TIM", "time"),
}


def export_code(label: str) -> str:
    """Return the short export code of a label, e.g. for CoNLL-style output."""
    return ENTITY_TYPES[label][0]


def labels_with_code(code: str) -> List[str]:
    """Return every label exported under the given short code, sorted."""
    return sorted(label for label, (short, _) in ENTITY_TYPES.items() if short == code)
