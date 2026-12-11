"""Low-level scanner: cuts raw text into typed pieces without dropping any character."""

import re
from typing import Iterable, Iterator, Tuple

KINDS = ("url", "word", "number", "space", "punct")

Piece = Tuple[int, str, str]
"""A scanned piece as a plain tuple ``(start, kind, text)``; tuples keep scanning cheap."""

_PIECE = re.compile(
    r"(?P<url>(?:https?://|www\.)\S*[^\s.,;:!?'\")\]])"
    r"|(?P<word>[^\W\d_]+(?:['’][^\W\d_]+)*)"
    r"|(?P<number>\d+(?:[.,]\d+)*)"
    r"|(?P<space>\s+)"
    r"|(?P<punct>.)",
    re.DOTALL,
)


def scan(text: str) -> Iterator[Piece]:
    """Yield ``(start, kind, text)`` triples that cover the whole input, in order.

    URLs (http://, https:// or www.) stop before trailing punctuation, words may
    contain inner apostrophes ("can't"), numbers may contain inner dots or commas,
    and every other non-space character is a one-character "punct" piece.
    """
    for match in _PIECE.finditer(text):
        yield match.start(), match.lastgroup, match.group()


def reassemble(pieces: Iterable[Piece]) -> str:
    """Join scanned pieces back into the original text."""
    return "".join(text for _, _, text in pieces)
