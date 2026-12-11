"""Present-tense paradigms of the three Spanish conjugation classes."""

from typing import Dict, NamedTuple, Tuple

SLOTS: Tuple[str, ...] = ("1sg", "2sg", "3sg", "1pl", "2pl", "3pl")

# Slots whose stem vowel carries the stress; stem-changing verbs use their changed stem here.
STRESSED_SLOTS = frozenset({"1sg", "2sg", "3sg", "3pl"})


class Paradigm(NamedTuple):
    ending: str                 # infinitive ending removed to get the stem
    suffixes: Tuple[str, ...]   # one suffix per slot, in SLOTS order


PARADIGMS: Dict[str, Paradigm] = {
    "first": Paradigm("ar", ("o", "as", "a", "amos", "áis", "an")),
    "second": Paradigm("er", ("o", "es", "e", "emos", "éis", "en")),
    "third": Paradigm("ir", ("o", "es", "e", "imos", "ís", "en")),
}
