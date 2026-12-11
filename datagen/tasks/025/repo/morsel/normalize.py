"""Normalization of raw text before tokenization."""

import re
import unicodedata

_TYPOGRAPHIC = str.maketrans({
    "‘": "'",    # left single quotation mark
    "’": "'",    # right single quotation mark, also used as apostrophe
    "‛": "'",
    "ʼ": "'",    # modifier letter apostrophe
    "“": '"',
    "”": '"',
    "„": '"',
    "–": "-",    # en dash
    "—": "-",    # em dash
    "−": "-",    # minus sign
    "…": "...",  # horizontal ellipsis
    " ": " ",    # no-break space
})

_SPACES = re.compile(r"[ \t]+")


def fold_marks(text: str) -> str:
    """Compose the text to NFC, then replace typographic quotes, apostrophes, dashes,
    ellipses and no-break spaces with their plain ASCII forms."""
    return unicodedata.normalize("NFC", text).translate(_TYPOGRAPHIC)


def squash_spaces(text: str) -> str:
    """Collapse runs of spaces and tabs into a single space and strip each line."""
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))


def strip_accents(text: str) -> str:
    """Remove combining accents, so that 'café' becomes 'cafe'."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
