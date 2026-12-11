"""Text analysis shared by indexing and querying."""

import re
from typing import List

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "with",
})

_TERM_RE = re.compile(r"[a-z0-9]+")


def terms_of(text: str) -> List[str]:
    """Lower-case the text, split it into alphanumeric runs and drop stopwords."""
    return [term for term in _TERM_RE.findall(text.lower()) if term not in STOPWORDS]


def highlight(text: str, terms: List[str], marker: str = "*") -> str:
    """Wrap every word of the text whose analyzed form is in terms with the marker."""
    wanted = set(terms)

    def wrap(match: "re.Match[str]") -> str:
        word = match.group(0)
        return f"{marker}{word}{marker}" if word.lower() in wanted else word

    return re.sub(r"[A-Za-z0-9]+", wrap, text)
