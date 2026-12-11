"""Glossing conventions (after the Leipzig Glossing Rules) enforced on every corpus example."""

import re
from typing import List, Sequence

# Standard grammatical abbreviations accepted in gloss lines; person digits 1-3 may be prefixed.
LEIPZIG_TAGS = frozenset({
    "A", "ABL", "ABS", "ACC", "ADJ", "ADV", "AGR", "ALL", "ANTIP", "APPL", "ART", "AUX", "BEN", "CAUS",
    "CLF", "COM", "COMP", "COMPL", "COND", "COP", "CVB", "DAT", "DECL", "DEF", "DEM", "DET", "DIST",
    "DISTR", "DU", "DUR", "ERG", "EXCL", "F", "FOC", "FUT", "GEN", "IMP", "INCL", "IND", "INDF", "INF",
    "INS", "INTR", "IPFV", "IRR", "LOC", "M", "N", "NEG", "NMLZ", "NOM", "OBJ", "OBL", "P", "PASS",
    "PFV", "PL", "POSS", "PRED", "PRF", "PROG", "PROH", "PROX", "PRS", "PST", "PTCP", "PURP", "Q",
    "QUOT", "RECP", "REFL", "REL", "RES", "S", "SBJ", "SBJV", "SG", "TOP", "TR", "VOC",
})

_BOUNDARY = re.compile(r"[-=]")


class GlossError(ValueError):
    """An example that breaks a glossing convention; ``code`` names the rule and ``word`` is the
    1-based position of the offending word (0 when the whole line is at fault)."""

    def __init__(self, code: str, word: int, message: str) -> None:
        super().__init__(f"{code} (word {word}): {message}")
        self.code = code
        self.word = word


def gram_labels(piece: str) -> List[str]:
    """Grammatical labels of one gloss piece: its all-capital '.'-separated elements, minus a leading
    person digit ('GEN.PL' -> ['GEN', 'PL'], '1PL' -> ['PL'], 'come.out' -> [])."""
    labels = []
    for element in piece.split("."):
        core = element[1:] if len(element) > 1 and element[0] in "123" else element
        if core.isupper():
            labels.append(core)
    return labels


def check_glossing(words: Sequence[str], glosses: Sequence[str]) -> None:
    """Check a segmented object-language line against its gloss line; raise GlossError at the first problem.

    'IGT-WORDS' (word 0) if the word counts differ; then word by word: 'IGT-HYPHEN' / 'IGT-CLITIC' if the numbers
    of '-' / '=' boundaries differ, 'IGT-EMPTY' for an empty piece, 'IGT-ABBR' for a label not in LEIPZIG_TAGS.
    """
    if len(words) != len(glosses):
        raise GlossError("IGT-WORDS", 0, f"{len(words)} words but {len(glosses)} glosses")
    for position, (word, gloss) in enumerate(zip(words, glosses), start=1):
        for mark, code in (("-", "IGT-HYPHEN"), ("=", "IGT-CLITIC")):
            if word.count(mark) != gloss.count(mark):
                raise GlossError(code, position, f"{word!r} and {gloss!r} differ in {mark!r} boundaries")
        gloss_pieces = _BOUNDARY.split(gloss)
        if not all(_BOUNDARY.split(word)) or not all(gloss_pieces):
            raise GlossError("IGT-EMPTY", position, f"{word!r} / {gloss!r} contains an empty piece")
        for piece in gloss_pieces:
            unknown = [label for label in gram_labels(piece) if label not in LEIPZIG_TAGS]
            if unknown:
                raise GlossError("IGT-ABBR", position, f"unknown abbreviation {unknown[0]!r} in {gloss!r}")


def unknown_labels(glosses: Sequence[str]) -> List[str]:
    """Every grammatical label in the gloss words that is not a standard abbreviation, in order of appearance."""
    found: List[str] = []
    for gloss in glosses:
        for piece in _BOUNDARY.split(gloss):
            for label in gram_labels(piece):
                if label not in LEIPZIG_TAGS and label not in found:
                    found.append(label)
    return found
