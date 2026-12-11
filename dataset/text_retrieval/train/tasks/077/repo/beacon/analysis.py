"""Text analysis shared by indexing and querying, so both sides produce the same terms."""

import re
from functools import partial
from typing import FrozenSet, List

STOPWORDS: FrozenSet[str] = frozenset(
    {"a", "an", "and", "are", "for", "in", "is", "of", "on", "or", "the", "to", "with"}
)
_WORD_RE = re.compile(r"[a-z0-9]+")


def fold_plural(token: str) -> str:
    """Turn a plural into its singular: 'ies' -> 'y' for words over four letters, otherwise drop
    one final 's' (but not 'ss') from words over three letters."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def analyze(text: str, stopwords: FrozenSet[str] = STOPWORDS) -> List[str]:
    """Lower-case text, split it into alphanumeric tokens, drop stopwords and fold plurals."""
    tokens = _WORD_RE.findall(text.lower())
    return [fold_plural(token) for token in tokens if token not in stopwords]


# Keeps every word; used when displaying matched phrases.
analyze_verbatim = partial(analyze, stopwords=frozenset())
