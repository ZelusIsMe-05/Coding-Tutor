"""Registry of the tagsets nametag understands and how they collapse onto coarse tags."""

from dataclasses import dataclass
from typing import Dict, List, Mapping

FALLBACK_TAG = "X"

_UD_TAGS = ("ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART",
            "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X")

_PTB_TO_UD = {
    "CC": "CCONJ", "CD": "NUM", "DT": "DET", "EX": "PRON", "IN": "ADP",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ", "MD": "AUX",
    "NN": "NOUN", "NNS": "NOUN", "NNP": "PROPN", "NNPS": "PROPN",
    "PDT": "DET", "POS": "PART", "PRP": "PRON", "PRP$": "PRON",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV", "RP": "ADP", "TO": "PART", "UH": "INTJ",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB", "VBP": "VERB", "VBZ": "VERB",
    "WDT": "DET", "WP": "PRON", "WP$": "PRON", "WRB": "ADV",
    ".": "PUNCT", ",": "PUNCT", ":": "PUNCT", "``": "PUNCT", "''": "PUNCT",
}

_ALIASES = {"universal": "ud", "upos": "ud", "penn": "ptb", "treebank": "ptb"}


class UnknownTagset(KeyError):
    """Raised when a tagset name or alias is not registered."""


@dataclass(frozen=True)
class Tagset:
    """A named tagset and the coarse tag each of its tags collapses onto."""

    name: str
    coarse_map: Mapping[str, str]
    fallback: str = FALLBACK_TAG

    def coarsen(self, tag: str) -> str:
        """Coarse tag for `tag`, matched case-insensitively; unknown tags get the fallback tag."""
        return self.coarse_map.get(tag.strip().upper(), self.fallback)

    def coarse_tags(self) -> List[str]:
        """Sorted coarse tags this tagset can produce, fallback included."""
        return sorted(set(self.coarse_map.values()) | {self.fallback})


_REGISTRY: Dict[str, Tagset] = {}


def register(tagset: Tagset) -> Tagset:
    """Add a tagset to the registry under its lower-cased name, replacing any older entry."""
    _REGISTRY[tagset.name.lower()] = tagset
    return tagset


def lookup_tagset(name: str) -> Tagset:
    """Resolve a tagset name or alias, ignoring case and surrounding spaces.

    Raises UnknownTagset when neither a registered name nor an alias matches.
    """
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    try:
        return _REGISTRY[key]
    except KeyError:
        raise UnknownTagset(name) from None


def registered_names() -> List[str]:
    """Names of all registered tagsets, sorted."""
    return sorted(_REGISTRY)


register(Tagset("ud", {tag: tag for tag in _UD_TAGS}))
register(Tagset("ptb", _PTB_TO_UD))
