"""The Universal POS tag set, grouped and ordered the way every tagtally report lists it."""

from typing import Dict, Tuple

OPEN_CLASS = ("NOUN", "PROPN", "VERB", "ADJ", "ADV", "INTJ")
CLOSED_CLASS = ("ADP", "AUX", "CCONJ", "DET", "NUM", "PART", "PRON", "SCONJ")
OTHER = ("PUNCT", "SYM", "X")
UPOS = OPEN_CLASS + CLOSED_CLASS + OTHER

_POSITION: Dict[str, int] = {tag: i for i, tag in enumerate(UPOS)}


def tag_order(tag: str) -> Tuple[int, str]:
    """Sort key for tags: open-class, then closed-class, then other tags, each group in UPOS order.

    Tags outside the tag set come after all known tags, alphabetically.
    """
    return (_POSITION.get(tag, len(UPOS)), tag)


def is_open_class(tag: str) -> bool:
    """True for content-word tags such as NOUN or VERB."""
    return tag in OPEN_CLASS


def is_known(tag: str) -> bool:
    """True when the tag belongs to the Universal POS tag set."""
    return tag in _POSITION
