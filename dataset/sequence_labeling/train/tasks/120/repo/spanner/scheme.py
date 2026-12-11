"""The BIO tagging scheme: tag parsing, label aliases and sequence validation."""

import re
from typing import List, Sequence, Tuple

OUTSIDE = "O"

# Rule codes carried by TagSchemeError.
MALFORMED_TAG = "E101"
ORPHAN_INSIDE = "E102"

# Older corpora use long or OntoNotes-style names; everything is folded to the CoNLL label set.
LABEL_ALIASES = {
    "PERSON": "PER",
    "LOCATION": "LOC",
    "GPE": "LOC",
    "ORGANIZATION": "ORG",
    "NORP": "MISC",
}

_TAG = re.compile(r"^([BI])-([A-Z][A-Z_]*)$")


class TagSchemeError(ValueError):
    """A tag sequence that breaks the BIO scheme; carries the rule code and the token index."""

    def __init__(self, code: str, index: int, detail: str) -> None:
        super().__init__("{code} at token {index}: {detail}".format(code=code, index=index, detail=detail))
        self.code = code
        self.index = index


def split_tag(tag: str) -> Tuple[str, str]:
    """Split a BIO tag into prefix and canonical label: 'B-GPE' -> ('B', 'LOC'), 'O' -> ('O', '').

    Raises ValueError for a tag that is neither 'O' nor B-/I- followed by an upper-case label.
    """
    if tag == OUTSIDE:
        return OUTSIDE, ""
    match = _TAG.match(tag)
    if match is None:
        raise ValueError(f"malformed tag {tag!r}")
    prefix, label = match.groups()
    return prefix, LABEL_ALIASES.get(label, label)


def validate_bio(tags: Sequence[str]) -> None:
    """Raise TagSchemeError for the first tag that is malformed (code E101) or that is an I- tag
    not continuing an entity with the same canonical label (code E102); return None otherwise."""
    open_label = ""
    for index, tag in enumerate(tags):
        try:
            prefix, label = split_tag(tag)
        except ValueError:
            raise TagSchemeError(MALFORMED_TAG, index, f"malformed tag {tag!r}") from None
        if prefix == "I" and label != open_label:
            raise TagSchemeError(ORPHAN_INSIDE, index, f"{tag} does not continue an entity")
        open_label = label


def repair_bio(tags: Sequence[str]) -> List[str]:
    """Turn every I- tag that does not continue an entity into a B- tag; malformed tags become 'O'."""
    repaired: List[str] = []
    open_label = ""
    for tag in tags:
        try:
            prefix, label = split_tag(tag)
        except ValueError:
            repaired.append(OUTSIDE)
            open_label = ""
            continue
        if prefix == "I" and label != open_label:
            tag = "B" + tag[1:]
        repaired.append(tag)
        open_label = label
    return repaired
