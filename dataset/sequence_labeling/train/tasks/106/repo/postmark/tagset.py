"""The Universal Dependencies part-of-speech tag set and its integer encoding."""

from typing import Dict, Tuple

# Tag ids are positions in this tuple, which follows the alphabetical order of the UD guidelines.
UPOS: Tuple[str, ...] = (
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
)

_INDEX: Dict[str, int] = {tag: i for i, tag in enumerate(UPOS)}

# Older Penn-style coarse tags that annotators still type by habit.
_ALIASES = {"CONJ": "CCONJ", "PRT": "PART", ".": "PUNCT"}


class UnknownTag(KeyError):
    """Raised for a tag that is neither a UPOS tag nor a known alias."""


def encode_tag(tag: str) -> int:
    """Return the integer id of a UPOS tag (case-insensitive, legacy aliases accepted)."""
    key = tag.strip().upper()
    key = _ALIASES.get(key, key)
    try:
        return _INDEX[key]
    except KeyError:
        raise UnknownTag(tag) from None
