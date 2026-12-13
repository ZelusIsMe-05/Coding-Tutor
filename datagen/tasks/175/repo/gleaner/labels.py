"""Helpers for the label strings that annotators attach to documents."""

import re
from typing import Iterable, List

_SEPARATORS = re.compile(r"[\s_/\-]+")


def canonical_label(raw: str) -> str:
    """Case-fold a label and join its words with single hyphens ('Billing_Issue ' -> 'billing-issue').

    Spaces, underscores, slashes and hyphens all count as word separators; a label made
    only of separators becomes the empty string.
    """
    return _SEPARATORS.sub("-", raw.strip().casefold()).strip("-")


def display_label(label: str) -> str:
    """Turn a canonical label back into capitalized words for reports."""
    return " ".join(part.capitalize() for part in label.split("-"))


def distinct_labels(raw_labels: Iterable[str]) -> List[str]:
    """Sorted canonical forms of the given labels, without duplicates or blanks."""
    return sorted({canonical_label(label) for label in raw_labels} - {""})
