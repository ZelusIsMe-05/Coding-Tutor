"""Tag cleaning shared by the readers and the agreement tools.

Annotators export tags from different tools, so the same label shows up with
chunk prefixes, odd casing, uncertainty marks or long-form names. Everything
that compares tags goes through `canonical_tag` first.
"""

from typing import Dict, FrozenSet, Iterable, List

OUTSIDE = "O"

_SCHEME_PREFIXES = ("B-", "I-", "E-", "S-", "L-", "U-")
_OUTSIDE_MARKERS: FrozenSet[str] = frozenset({"", "O", "_", "-"})
_ALIASES: Dict[str, str] = {
    "PERSON": "PER",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "COMPANY": "ORG",
    "LOCATION": "LOC",
    "GPE": "LOC",
    "PLACE": "LOC",
}


def canonical_tag(raw: str) -> str:
    """Clean an annotator's raw tag into the project tag set.

    Keeps only the part before a '|' (secondary labels), drops trailing '?' marks
    and one BIOES/BILOU prefix, upper-cases, then maps aliases (PERSON -> PER,
    ORGANIZATION -> ORG, GPE -> LOC, ...). Blank, 'O', '_' and '-' all become 'O'.
    """
    tag = raw.split("|", 1)[0].strip().rstrip("?").upper()
    for prefix in _SCHEME_PREFIXES:
        if tag.startswith(prefix):
            tag = tag[len(prefix):]
            break
    if tag in _OUTSIDE_MARKERS:
        return OUTSIDE
    return _ALIASES.get(tag, tag)


def is_entity(raw: str) -> bool:
    """True when the raw tag marks some entity once cleaned."""
    return canonical_tag(raw) != OUTSIDE


def tag_inventory(raw_tags: Iterable[str]) -> List[str]:
    """Sorted entity types found among the raw tags after cleaning; 'O' is left out."""
    return sorted({canonical_tag(tag) for tag in raw_tags} - {OUTSIDE})
