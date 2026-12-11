"""Closed word lists used by the tokenizers."""

from typing import Dict, FrozenSet, Optional, Tuple

# Contractions, keyed by their lower-case spelling with a plain "'" apostrophe.
# Each value is (split_at, host_norm, clitic_norm):
#   split_at     index at which the surface is cut into a host and a clitic part,
#                following the Penn Treebank convention ("can't" -> "ca" + "n't");
#   host_norm    the full word the host part stands for;
#   clitic_norm  the full word the clitic part stands for.
CONTRACTIONS: Dict[str, Tuple[int, str, str]] = {
    "ain't": (2, "is", "not"),
    "aren't": (3, "are", "not"),
    "can't": (2, "can", "not"),
    "couldn't": (5, "could", "not"),
    "didn't": (3, "did", "not"),
    "doesn't": (4, "does", "not"),
    "don't": (2, "do", "not"),
    "isn't": (2, "is", "not"),
    "won't": (2, "will", "not"),
    "i'm": (1, "i", "am"),
    "it's": (2, "it", "is"),
    "let's": (3, "let", "us"),
    "she'd": (3, "she", "would"),
    "they're": (4, "they", "are"),
    "we'll": (2, "we", "will"),
    "you've": (3, "you", "have"),
    "y'all": (1, "you", "all"),
}

# Abbreviations whose final period belongs to the word.
ABBREVIATIONS: FrozenSet[str] = frozenset({
    "dr.", "e.g.", "etc.", "i.e.", "jr.", "mr.", "mrs.", "ms.", "prof.", "st.", "vs.",
})


def expansion(word: str) -> Optional[str]:
    """Return the two-word expansion of a contraction ("won't" -> "will not"), or None."""
    entry = CONTRACTIONS.get(word.lower())
    if entry is None:
        return None
    _, host_norm, clitic_norm = entry
    return f"{host_norm} {clitic_norm}"
