"""Character-level normalization applied before tokenization."""

import re
from typing import Dict

# Typographic marks that writers (and word processors) use in place of "'".
_APOSTROPHE_LIKE = "‘’ʼ′´`"
_APOSTROPHES: Dict[int, str] = {ord(ch): "'" for ch in _APOSTROPHE_LIKE}
_DOUBLE_QUOTES: Dict[int, str] = {ord(ch): '"' for ch in "“”„«»"}

_SPACES_RE = re.compile(r"[ \t ]+")


def fold_apostrophes(text: str) -> str:
    """Replace curly quotes, primes, accents and the modifier-letter apostrophe with "'".

    The replacement is one character for one character, so offsets are preserved.
    """
    return text.translate(_APOSTROPHES)


def fold_double_quotes(text: str) -> str:
    """Replace typographic double quotes and guillemets with '"' (length-preserving)."""
    return text.translate(_DOUBLE_QUOTES)


def squeeze_spaces(text: str) -> str:
    """Collapse runs of spaces, tabs and no-break spaces into one space and strip the ends."""
    return _SPACES_RE.sub(" ", text).strip()
