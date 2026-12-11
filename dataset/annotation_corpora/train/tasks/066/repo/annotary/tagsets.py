"""Registry of tag sets that map tool-specific label codes onto canonical labels."""

from typing import Dict, Iterable, List


class UnknownTag(KeyError):
    """Raised when a label code is not part of a tag set."""


class UnknownTagset(LookupError):
    """Raised when no tag set is registered under a name or alias."""


class Tagset:
    """A named mapping from label codes (as tools emit them) to canonical labels."""

    def __init__(self, name: str, labels: Dict[str, str]) -> None:
        self.name = name
        self._labels = dict(labels)

    def resolve(self, code: str) -> str:
        """Return the canonical label of `code` (codes are case-sensitive); raises UnknownTag."""
        try:
            return self._labels[code]
        except KeyError:
            raise UnknownTag(f"{code!r} is not a {self.name} tag") from None

    def codes(self) -> List[str]:
        """All codes of the tag set, sorted."""
        return sorted(self._labels)

    def canonical_labels(self) -> List[str]:
        """The distinct canonical labels the codes map to, sorted."""
        return sorted(set(self._labels.values()))


_REGISTRY: Dict[str, Tagset] = {}


def register_tagset(tagset: Tagset, aliases: Iterable[str] = ()) -> Tagset:
    """Register a tag set under its name and any aliases (case-insensitive) and return it."""
    for key in (tagset.name, *aliases):
        _REGISTRY[key.lower()] = tagset
    return tagset


def get_tagset(name: str) -> Tagset:
    """Return the tag set registered under `name` or one of its aliases, ignoring case.

    The returned Tagset's resolve(code) maps a tool's label code to the canonical label.
    Raises UnknownTagset if nothing is registered under the name.
    """
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise UnknownTagset(name) from None


def registered_names() -> List[str]:
    """Every registered name and alias, sorted."""
    return sorted(_REGISTRY)


register_tagset(
    Tagset("conll2003", {"PER": "person", "ORG": "organization", "LOC": "location", "MISC": "misc"}),
    aliases=("conll",),
)
register_tagset(
    Tagset("ontonotes5", {
        "PERSON": "person", "ORG": "organization", "GPE": "location", "LOC": "location",
        "FAC": "facility", "NORP": "group", "DATE": "date", "EVENT": "event",
    }),
    aliases=("onto", "on5"),
)
