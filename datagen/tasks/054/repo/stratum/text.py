"""Plain-text helpers: character offsets of tokens."""

import re
from typing import List, Sequence, Tuple

_TOKEN = re.compile(r"\w+|[^\w\s]")


def token_offsets(text: str) -> List[Tuple[int, int]]:
    """Split text into words and single punctuation marks and return their
    (start, end) character offsets, end exclusive, in text order."""
    return [(match.start(), match.end()) for match in _TOKEN.finditer(text)]


def token_texts(text: str, offsets: Sequence[Tuple[int, int]]) -> List[str]:
    """Surface strings of the tokens described by offsets."""
    return [text[start:end] for start, end in offsets]
