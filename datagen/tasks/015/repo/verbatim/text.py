"""Word segmentation with character offsets, shared by every matcher in verbatim."""

import re
import unicodedata
from typing import List, NamedTuple

_WORD_RE = re.compile(r"\w+(?:['’]\w+)*")


class Span(NamedTuple):
    """A word of a text: its folded form and its offsets in the original text."""

    text: str
    start: int
    end: int


def fold(word: str) -> str:
    """Lower-case a word, strip its accents and straighten curly apostrophes ('Café' -> 'cafe')."""
    decomposed = unicodedata.normalize("NFKD", word.replace("’", "'"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def word_spans(text: str) -> List[Span]:
    """Every word of the text, folded, with its start and end offsets in the original string."""
    return [Span(fold(m.group()), m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def word_count(text: str) -> int:
    """Number of words in the text, counted the same way as word_spans."""
    return sum(1 for _ in _WORD_RE.finditer(text))
