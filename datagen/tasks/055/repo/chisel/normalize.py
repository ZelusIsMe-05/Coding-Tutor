"""Cleanup applied to raw text before any tokenization."""

import unicodedata
from typing import Sequence

from chisel.errors import UndecodableInput

_STRAIGHTEN = str.maketrans({
    "‘": "'", "’": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "‟": '"', "«": '"', "»": '"',
})
# zero-width space / non-joiner / joiner, word joiner, byte-order mark and soft hyphen
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"))


def clean(text: str) -> str:
    """NFKC-normalize text, straighten curly quotes and apostrophes, delete zero-width
    characters and soft hyphens (joining the pieces around them), and collapse every
    run of whitespace into one space with no leading or trailing space."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_STRAIGHTEN).translate(_INVISIBLE)
    return " ".join(text.split())


def decode(data: bytes, encodings: Sequence[str] = ("utf-8", "cp1252")) -> str:
    """Decode raw bytes with the first encoding that works; raise UndecodableInput otherwise."""
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UndecodableInput(f"could not decode {len(data)} bytes with {', '.join(encodings)}")
