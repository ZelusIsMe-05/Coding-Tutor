"""Special cases: words the tokenizer always splits into fixed pieces."""

from typing import Dict, List, Optional

from cleaver.errors import SpecialCaseError

# Maps a lower-cased word to its pieces, in order. Each piece is a dict with the
# key "orth" (the piece's lower-cased spelling) and, optionally, "norm" (its
# normalized form); a piece without "norm" is its own normal form. The orths of
# an entry always spell out the word exactly.
SPECIAL_CASES: Dict[str, List[Dict[str, str]]] = {
    "can't": [{"orth": "ca", "norm": "can"}, {"orth": "n't", "norm": "not"}],
    "won't": [{"orth": "wo", "norm": "will"}, {"orth": "n't", "norm": "not"}],
    "don't": [{"orth": "do"}, {"orth": "n't", "norm": "not"}],
    "doesn't": [{"orth": "does"}, {"orth": "n't", "norm": "not"}],
    "isn't": [{"orth": "is"}, {"orth": "n't", "norm": "not"}],
    "i'm": [{"orth": "i"}, {"orth": "'m", "norm": "am"}],
    "you're": [{"orth": "you"}, {"orth": "'re", "norm": "are"}],
    "it's": [{"orth": "it"}, {"orth": "'s", "norm": "is"}],
    "let's": [{"orth": "let"}, {"orth": "'s", "norm": "us"}],
    "cannot": [{"orth": "can"}, {"orth": "not"}],
    "gonna": [{"orth": "gon", "norm": "going"}, {"orth": "na", "norm": "to"}],
    "wanna": [{"orth": "wan", "norm": "want"}, {"orth": "na", "norm": "to"}],
}


def add_special_case(word: str, pieces: List[Dict[str, str]]) -> None:
    """Register or replace a special case after checking that its orths spell the word."""
    key = word.lower()
    spelled = "".join(piece["orth"] for piece in pieces)
    if spelled != key:
        raise SpecialCaseError(word, spelled)
    SPECIAL_CASES[key] = [dict(piece) for piece in pieces]


def remove_special_case(word: str) -> Optional[List[Dict[str, str]]]:
    """Forget a special case; return its pieces, or None if it was not registered."""
    return SPECIAL_CASES.pop(word.lower(), None)
