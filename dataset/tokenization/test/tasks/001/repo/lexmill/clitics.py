"""Penn-Treebank-style splitting of English contractions into stem and clitic."""

from typing import Dict, List, Tuple

# Tried in this order; "n't" takes the n with it, as in the Penn Treebank.
_CLITICS: Tuple[str, ...] = ("n't", "'re", "'ve", "'ll", "'s", "'m", "'d")

# Fused forms without an apostrophe, mapped to the index where they split.
_FUSED: Dict[str, int] = {"cannot": 3, "gonna": 3, "gotta": 3, "wanna": 3}


def _straight(word: str) -> str:
    """Replace typographic apostrophes with ASCII ones (used for matching only)."""
    return word.replace("’", "'")


def split_contraction(word: str) -> List[str]:
    """Split a word into stem and clitic following Penn Treebank conventions.

    "can't" -> ["ca", "n't"], "they're" -> ["they", "'re"], "cannot" -> ["can", "not"].
    Matching ignores case and apostrophe style, but the pieces keep the original
    characters and always concatenate back to the word. Words without a known
    clitic come back as a one-item list.
    """
    lowered = _straight(word).lower()
    if lowered in _FUSED:
        cut = _FUSED[lowered]
        return [word[:cut], word[cut:]]
    for clitic in _CLITICS:
        if lowered.endswith(clitic) and len(lowered) > len(clitic):
            cut = len(word) - len(clitic)
            return [word[:cut], word[cut:]]
    return [word]


def is_clitic(piece: str) -> bool:
    """True if piece is one of the clitics produced by split_contraction."""
    return _straight(piece).lower() in _CLITICS
