"""Tag sets: map the raw tags written by an annotation tool to canonical labels."""

from typing import Dict

# CoNLL-style entity tags. Locations and geo-political entities share one label.
CONLL: Dict[str, str] = {
    "PER": "person",
    "LOC": "place",
    "GPE": "place",
    "ORG": "organization",
    "MISC": "other",
}

# Coarse part-of-speech layer used by the treebank exports.
COARSE_POS: Dict[str, str] = {
    "NN": "noun",
    "NNS": "noun",
    "VB": "verb",
    "VBD": "verb",
    "JJ": "adjective",
}
