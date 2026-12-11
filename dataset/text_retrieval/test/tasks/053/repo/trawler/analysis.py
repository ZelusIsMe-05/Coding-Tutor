"""Text analysis shared by indexing and querying."""

import re
from typing import List

from trawler.settings import MIN_TERM_LENGTH, STOPWORDS

_WORD = re.compile(r"[a-z0-9]+")


def fold_plural(token: str) -> str:
    """Reduce simple English plurals: 'ies' becomes 'y', and one final 's' (not 'ss') is
    dropped from tokens longer than three characters."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def analyze(text: str) -> List[str]:
    """Lower-case text, split it on every non-alphanumeric character, drop stopwords,
    fold plurals and drop tokens that end up too short. Keeps repeats and order."""
    terms = []
    for token in _WORD.findall(text.lower()):
        if token in STOPWORDS:
            continue
        token = fold_plural(token)
        if len(token) >= MIN_TERM_LENGTH:
            terms.append(token)
    return terms
