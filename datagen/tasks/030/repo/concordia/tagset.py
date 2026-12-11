"""Entity tag sets: canonical labels, aliases and chunk prefixes."""

from typing import Dict, FrozenSet, Iterable

_CHUNK_PREFIXES = ("B-", "I-", "E-", "S-", "L-", "U-")

ALIASES: Dict[str, str] = {
    "PER": "PERSON",
    "PERS": "PERSON",
    "ORG": "ORGANIZATION",
    "ORGANISATION": "ORGANIZATION",
    "LOC": "LOCATION",
    "GPE": "LOCATION",
    "MISC": "OTHER",
}


def canonical_label(label: str) -> str:
    """Map a label to the project's canonical tag.

    The label is trimmed and upper-cased, a BIO/BILOU prefix such as 'B-' is dropped,
    and aliases are resolved (PER -> PERSON, GPE -> LOCATION, MISC -> OTHER, ...).
    """
    tag = label.strip().upper()
    if tag.startswith(_CHUNK_PREFIXES):
        tag = tag[2:]
    return ALIASES.get(tag, tag)


class TagSet:
    """A closed inventory of canonical entity labels."""

    def __init__(self, labels: Iterable[str]) -> None:
        self._labels: FrozenSet[str] = frozenset(canonical_label(label) for label in labels)

    @classmethod
    def conll(cls) -> "TagSet":
        """The four entity types of the CoNLL-2003 shared task."""
        return cls(["PER", "ORG", "LOC", "MISC"])

    @staticmethod
    def is_outside(label: str) -> bool:
        """True for the chunk tag that marks tokens outside every entity."""
        return label.strip().upper() == "O"

    def __contains__(self, label: str) -> bool:
        return canonical_label(label) in self._labels

    def __len__(self) -> int:
        return len(self._labels)
