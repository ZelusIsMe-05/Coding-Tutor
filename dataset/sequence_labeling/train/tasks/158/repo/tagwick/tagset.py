"""Tag parsing for the tagwick entity tagger."""

from typing import Iterable, NamedTuple, Optional, Set

# Prefixes the taggers may emit, folded onto plain BIO. The CRF backend speaks BIOES.
_PREFIX_FOLD = {"B": "B", "I": "I", "S": "B", "E": "I"}


class UnknownTagError(ValueError):
    """Raised when a tag string belongs to no scheme the tagger understands."""


class BioTag(NamedTuple):
    """A tag split into its BIO prefix ('B', 'I' or 'O') and its entity type (None for 'O')."""

    prefix: str
    etype: Optional[str] = None

    @classmethod
    def parse(cls, raw: str) -> "BioTag":
        """Parse 'B-PER', 'I-LOC' or 'O' into a BioTag with fields prefix and etype.

        BIOES tags are folded onto BIO: 'S-X' reads as 'B-X' and 'E-X' as 'I-X'.
        The entity type is returned as written. Raises UnknownTagError for anything else.
        """
        text = raw.strip()
        if text == "O":
            return cls.outside()
        prefix, sep, etype = text.partition("-")
        if not sep or not etype or prefix not in _PREFIX_FOLD:
            raise UnknownTagError(f"cannot parse tag {raw!r}")
        return cls(_PREFIX_FOLD[prefix], etype)

    @staticmethod
    def outside() -> "BioTag":
        """The tag of tokens outside every entity."""
        return BioTag("O")

    def render(self) -> str:
        """Format the tag back into its 'B-PER' / 'O' string form."""
        return "O" if self.prefix == "O" else f"{self.prefix}-{self.etype}"


def entity_types(tags: Iterable[str]) -> Set[str]:
    """The set of entity types mentioned in a tag sequence, as written."""
    return {tag.etype for tag in map(BioTag.parse, tags) if tag.etype is not None}


def is_well_formed(tags: Iterable[str]) -> bool:
    """True if every I- tag continues a B- or I- tag of the same type."""
    previous = BioTag.outside()
    for tag in map(BioTag.parse, tags):
        if tag.prefix == "I" and (previous.prefix == "O" or previous.etype != tag.etype):
            return False
        previous = tag
    return True
