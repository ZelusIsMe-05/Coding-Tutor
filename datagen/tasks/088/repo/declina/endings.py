"""Case endings of the three noun declensions."""

from typing import Dict, Optional, Tuple

Row = Tuple[Optional[str], str, str]

# One table per declension class. Rows follow the case order of the project's grammar
# (nominative, vocative, accusative, genitive, dative, ablative), singular rows first.
# Each row is (ending, case, number); an ending of None means "the lemma itself".
ENDINGS: Dict[str, Tuple[Row, ...]] = {
    "1": (
        (None, "nom", "sg"), ("a", "voc", "sg"), ("am", "acc", "sg"),
        ("ae", "gen", "sg"), ("ae", "dat", "sg"), ("a", "abl", "sg"),
        ("ae", "nom", "pl"), ("ae", "voc", "pl"), ("as", "acc", "pl"),
        ("arum", "gen", "pl"), ("is", "dat", "pl"), ("is", "abl", "pl"),
    ),
    "2": (
        (None, "nom", "sg"), ("e", "voc", "sg"), ("um", "acc", "sg"),
        ("i", "gen", "sg"), ("o", "dat", "sg"), ("o", "abl", "sg"),
        ("i", "nom", "pl"), ("i", "voc", "pl"), ("os", "acc", "pl"),
        ("orum", "gen", "pl"), ("is", "dat", "pl"), ("is", "abl", "pl"),
    ),
    "3": (
        (None, "nom", "sg"), (None, "voc", "sg"), ("em", "acc", "sg"),
        ("is", "gen", "sg"), ("i", "dat", "sg"), ("e", "abl", "sg"),
        ("es", "nom", "pl"), ("es", "voc", "pl"), ("es", "acc", "pl"),
        ("um", "gen", "pl"), ("ibus", "dat", "pl"), ("ibus", "abl", "pl"),
    ),
}

GENITIVE_SINGULAR = {"1": "ae", "2": "i", "3": "is"}


def oblique_stem(genitive: str, declension: str) -> str:
    """Return the stem used outside the nominative: the genitive singular minus its class ending."""
    ending = GENITIVE_SINGULAR[declension]
    if not genitive.endswith(ending) or len(genitive) == len(ending):
        raise ValueError(f"{genitive!r} is not a class {declension} genitive")
    return genitive[: len(genitive) - len(ending)]


def classes() -> Tuple[str, ...]:
    """Return the declension classes that have an ending table, in numeric order."""
    return tuple(sorted(ENDINGS))
