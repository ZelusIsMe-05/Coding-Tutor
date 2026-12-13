"""Text analysis shared by indexing and querying."""

import re
from typing import List, Tuple

STOPWORDS = frozenset({"a", "an", "and", "in", "of", "on", "the", "to"})

_TOKEN_RE = re.compile(r"[^\W_]+")


def term_positions(text: str) -> List[Tuple[str, int]]:
    """Return (term, position) pairs for the indexable terms of `text`.

    Text is lower-cased and split into runs of letters and digits. Stopwords are
    dropped but still use up a position, so phrases keep their gaps.
    """
    return [
        (token, position)
        for position, token in enumerate(_TOKEN_RE.findall(text.lower()))
        if token not in STOPWORDS
    ]


def query_terms(text: str) -> List[str]:
    """Return the distinct terms of a free-text query, in first-seen order."""
    return list(dict.fromkeys(term for term, _ in term_positions(text)))
