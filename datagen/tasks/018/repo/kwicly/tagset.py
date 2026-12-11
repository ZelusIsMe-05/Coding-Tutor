"""Mapping from Penn Treebank tags to the coarse tag set used by kwicly queries."""

from typing import Dict, Tuple

COARSE_TAGS = frozenset({
    "NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON", "DET",
    "ADP", "NUM", "CCONJ", "PART", "INTJ", "PUNCT", "SYM", "X",
})

# Exact entries win over prefixes: possessive pronouns behave like determiners and
# modals are auxiliaries in the coarse scheme.
_EXACT: Dict[str, str] = {
    "PRP$": "DET", "WP$": "DET", "DT": "DET", "PDT": "DET", "WDT": "DET",
    "MD": "AUX", "IN": "ADP", "TO": "PART", "POS": "PART", "RP": "PART",
    "CC": "CCONJ", "CD": "NUM", "UH": "INTJ", "EX": "PRON",
    ",": "PUNCT", ".": "PUNCT", ":": "PUNCT", "``": "PUNCT", "''": "PUNCT",
    "-LRB-": "PUNCT", "-RRB-": "PUNCT", "$": "SYM", "#": "SYM",
}

# Checked in order, so NNP must come before NN.
_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("NNP", "PROPN"), ("NN", "NOUN"), ("VB", "VERB"), ("JJ", "ADJ"),
    ("RB", "ADV"), ("WRB", "ADV"), ("PRP", "PRON"), ("WP", "PRON"),
)


def coarse_tag(tag: str) -> str:
    """Map a Penn Treebank tag to its coarse class: exact entries first (PRP$ -> DET, MD -> AUX,
    punctuation -> PUNCT), then the first matching prefix (NNP* -> PROPN before NN* -> NOUN).
    Tags that are already coarse are returned unchanged; anything else maps to 'X'."""
    tag = tag.strip().upper()
    if tag in COARSE_TAGS:
        return tag
    if tag in _EXACT:
        return _EXACT[tag]
    for prefix, coarse in _PREFIXES:
        if tag.startswith(prefix):
            return coarse
    return "X"
