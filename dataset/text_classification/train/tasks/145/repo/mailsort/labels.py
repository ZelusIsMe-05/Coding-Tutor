"""Label cleaning and the canonical label order shared by every exporter."""

from typing import Dict, Iterable, List, Tuple


def clean_label(label: str) -> str:
    """Strip surrounding whitespace from a label; empty labels are rejected."""
    cleaned = label.strip()
    if not cleaned:
        raise ValueError("labels must not be empty")
    return cleaned


def label_order_key(item: Tuple[str, int]) -> Tuple[int, str, str]:
    """Sort key for a (label, document count) pair.

    Labels with more documents come first; ties are broken by the case-folded
    name, and labels that differ only in case fall back to the exact name.
    """
    label, count = item
    return (-count, label.casefold(), label)


def encode_labels(labels: Iterable[str], table: Dict[str, int]) -> List[int]:
    """Map label names to the integer ids of a decoded label table (KeyError if unknown)."""
    return [table[clean_label(label)] for label in labels]
