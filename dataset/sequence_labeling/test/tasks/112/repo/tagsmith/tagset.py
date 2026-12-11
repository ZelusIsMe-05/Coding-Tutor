"""The project's Universal POS tagset and its canonical order."""

from typing import Iterable, List

# Canonical order, used for display and for breaking ties between equally likely
# tags: function-word classes first, then open classes, then the leftovers.
UPOS_ORDER = (
    "DET", "ADP", "PRON", "AUX", "CCONJ", "SCONJ", "PART",
    "NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "INTJ", "PUNCT", "SYM", "X",
)
_RANK = {tag: position for position, tag in enumerate(UPOS_ORDER)}

CLOSED_CLASS = frozenset({"DET", "ADP", "PRON", "AUX", "CCONJ", "SCONJ", "PART", "NUM", "PUNCT"})


def tag_rank(tag: str) -> int:
    """Position of a tag in the canonical UPOS order (DET first); tags outside the tagset rank after all of them."""
    return _RANK.get(tag, len(UPOS_ORDER))


def is_closed_class(tag: str) -> bool:
    """True for tags whose word lists are small and fixed (determiners, adpositions, ...)."""
    return tag in CLOSED_CLASS


def sort_tags(tags: Iterable[str]) -> List[str]:
    """Distinct tags in canonical order; tags outside the tagset come last, alphabetically."""
    return sorted(set(tags), key=lambda tag: (tag_rank(tag), tag))
