"""Suffix stacking with Turkish-style vowel harmony and position classes."""

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

_BACK, _FRONT, _ROUNDED = "aıou", "eiöü", "ouöü"
_VOICELESS = "çfhkpsşt"


class MorphotacticsError(ValueError):
    """Raised when suffixes are stacked against the position-class order of the language."""


@dataclass(frozen=True)
class Suffix:
    """A bound morpheme: gloss tag, position class (lower slots attach first) and spelling template."""

    tag: str
    slot: int
    template: str


DEFAULT_SUFFIXES = (
    Suffix("PL", 1, "lAr"),
    Suffix("P1SG", 2, "Im"), Suffix("P2SG", 2, "In"),
    Suffix("ACC", 3, "I"), Suffix("DAT", 3, "A"), Suffix("LOC", 3, "DA"), Suffix("ABL", 3, "DAn"),
)


def harmonize(word: str, template: str) -> str:
    """Spell out a suffix template after word: A -> a/e and I -> ı/i/u/ü by the word's last vowel, D -> t after
    a voiceless consonant, else d. After a vowel-final word a one-letter vowel template gets a buffer 'y' and a
    longer vowel-initial template loses its first vowel."""
    vowels = [ch for ch in word if ch in _BACK or ch in _FRONT]
    if not vowels:
        raise ValueError(f"{word!r} has no vowel to harmonize with")
    back, rounded = vowels[-1] in _BACK, vowels[-1] in _ROUNDED
    ends_in_vowel = word[-1] in _BACK or word[-1] in _FRONT
    if ends_in_vowel and template[:1] in ("A", "I"):
        template = "y" + template if len(template) == 1 else template[1:]
    out: List[str] = []
    for ch in template:
        if ch == "A":
            out.append("a" if back else "e")
        elif ch == "I":
            out.append(("u" if rounded else "ı") if back else ("ü" if rounded else "i"))
        elif ch == "D":
            out.append("t" if (out[-1] if out else word[-1]) in _VOICELESS else "d")
        else:
            out.append(ch)
    return "".join(out)


class Agglutinator:
    """Builds inflected words by stacking suffixes from an inventory onto a stem."""

    def __init__(self, suffixes: Iterable[Suffix] = DEFAULT_SUFFIXES) -> None:
        self._by_tag: Dict[str, Suffix] = {}
        for suffix in suffixes:
            if suffix.tag in self._by_tag:
                raise ValueError(f"duplicate suffix tag {suffix.tag!r}")
            self._by_tag[suffix.tag] = suffix

    def surface(self, stem: str, gloss: str) -> Tuple[str, List[str]]:
        """
        Inflects a stem by stacking the suffixes named in a gloss such as "PL.LOC" and returns the surface word together with its segmentation into morphs. Tags are separated by dots, surrounding spaces are ignored, tags are matched case-insensitively against this agglutinator's suffix inventory, and empty parts are skipped, so an empty gloss gives back the bare stem. Each suffix is spelled out with the language's harmony rules against the word built so far, so a suffix harmonizes with the suffixes before it and not only with the stem. Position classes must be filled in increasing order and at most once each; a gloss that breaks this order is rejected as a morphotactic violation, while a tag missing from the inventory raises KeyError.

        Input-Output Arguments
        :param self: Agglutinator. The agglutinator that holds the suffix inventory.
        :param stem: str. The bare lower-case stem, for example "ev".
        :param gloss: str. Dot-separated suffix tags in the order in which they attach.
        :return: Tuple[str, List[str]]. The inflected word and its morphs, the stem first.
        """
        tags = [part.strip().upper() for part in gloss.split(".") if part.strip()]
        word = stem
        morphs = [stem]
        last_slot = 0
        for tag in tags:
            suffix = self._by_tag[tag]
            if suffix.slot <= last_slot:
                raise MorphotacticsError(f"{tag} (slot {suffix.slot}) cannot follow slot {last_slot}")
            piece = harmonize(word, suffix.template)
            morphs.append(piece)
            word += piece
            last_slot = suffix.slot
        return word, morphs

    def known_tags(self) -> List[str]:
        """Tags of the inventory in attachment order (by slot, then alphabetically)."""
        return [s.tag for s in sorted(self._by_tag.values(), key=lambda s: (s.slot, s.tag))]
