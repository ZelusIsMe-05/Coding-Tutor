"""Text normalization for comparing mention strings."""

import unicodedata
from typing import List, Tuple

_ARTICLES = ("the", "a", "an")
_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"'}


def fold_quotes(text: str) -> str:
    """Apply NFKC and turn curly quotes into straight ones."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(_QUOTES.get(ch, ch) for ch in text)


def canonical_mention(text: str) -> str:
    """Case-fold, drop periods, treat hyphens as spaces, collapse whitespace, then remove a
    leading article (the/a/an) and a trailing possessive 's. May return an empty string."""
    folded = fold_quotes(text).casefold().replace(".", "").replace("-", " ")
    words = folded.split()
    if words and words[0] in _ARTICLES:
        words = words[1:]
    if words and words[-1].endswith("'s"):
        words[-1] = words[-1][:-2]
    return " ".join(word for word in words if word)


def parse_mentions(line: str) -> List[Tuple[str, str]]:
    """Read 'LABEL:text | LABEL:text' annotations into (label, text) pairs."""
    mentions = []
    for chunk in line.split("|"):
        if not chunk.strip():
            continue
        label, sep, text = chunk.partition(":")
        if not sep:
            raise ValueError(f"mention without a label: {chunk.strip()!r}")
        mentions.append((label.strip(), text.strip()))
    return mentions
