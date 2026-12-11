"""Tag sets and the registry that maps tag-set names to them."""

from typing import Dict, Iterable, List, Mapping, NamedTuple, Optional

from stratum.errors import UnknownLabel, UnknownTagSet


class Tag(NamedTuple):
    """One label of a tag set."""

    code: str
    description: str


class TagSet:
    """A named collection of tags plus aliases that older corpora used for them."""

    def __init__(self, name: str, tags: Iterable[Tag],
                 aliases: Optional[Mapping[str, str]] = None) -> None:
        self.name = name
        self._tags: Dict[str, Tag] = {tag.code: tag for tag in tags}
        self._aliases = {alias.upper(): code for alias, code in (aliases or {}).items()}

    def resolve(self, code: str) -> Tag:
        """Return the tag for a code or one of its aliases, ignoring case and surrounding
        spaces. Raises UnknownLabel for anything else."""
        key = code.strip().upper()
        key = self._aliases.get(key, key)
        try:
            return self._tags[key]
        except KeyError:
            raise UnknownLabel(f"{code!r} is not a label of tag set {self.name!r}") from None

    def codes(self) -> List[str]:
        """Canonical tag codes in definition order."""
        return list(self._tags)

    def __contains__(self, code: object) -> bool:
        if not isinstance(code, str):
            return False
        key = code.strip().upper()
        return self._aliases.get(key, key) in self._tags


_REGISTRY: Dict[str, TagSet] = {}


def register(tagset: TagSet) -> TagSet:
    """Make a tag set available to get_tagset under its lower-cased name."""
    _REGISTRY[tagset.name.lower()] = tagset
    return tagset


def get_tagset(name: str) -> TagSet:
    """Look up a registered tag set by name, ignoring case and surrounding spaces.
    Raises UnknownTagSet when nothing is registered under that name."""
    try:
        return _REGISTRY[name.strip().lower()]
    except KeyError:
        raise UnknownTagSet(f"no tag set named {name!r}") from None


register(TagSet(
    "ner-core",
    [Tag("PER", "person"), Tag("ORG", "organization"), Tag("LOC", "location"),
     Tag("MISC", "other named entity")],
    aliases={"PERSON": "PER", "GPE": "LOC", "FAC": "LOC", "COMPANY": "ORG", "NORP": "MISC"},
))

register(TagSet(
    "chunk-lite",
    [Tag("NP", "noun phrase"), Tag("VP", "verb phrase"), Tag("PP", "prepositional phrase")],
    aliases={"NOUN_PHRASE": "NP", "VERB_PHRASE": "VP"},
))
