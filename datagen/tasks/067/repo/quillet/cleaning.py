"""Cleaning rules applied to raw text before it is tokenized.

Every entry point of quillet runs text through ``scrub`` first, so the character
offsets reported by the tokenizer always refer to the scrubbed text.
"""

import re
import unicodedata

# Typographic characters that have a plain ASCII spelling in quillet's output.
_PLAIN = str.maketrans({
    "‘": "'",      # left single quotation mark
    "’": "'",      # right single quotation mark, typographic apostrophe
    "‚": "'",
    "“": '"',
    "”": '"',
    "„": '"',
    "–": "-",      # en dash
    "—": " -- ",   # em dash becomes a free-standing double hyphen
})
_INVISIBLE = re.compile("[­​‌‍⁠﻿]")
_LONG_RUN = re.compile(r"([!?.])\1{3,}")
_SPACES = re.compile(r"\s+")
_TAG = re.compile(r"<[^<>]+>")


def scrub(text: str) -> str:
    """Apply NFKC, drop soft hyphens and zero-width characters, straighten curly quotes,
    turn an en dash into "-" and an em dash into " -- ", cut runs of four or more
    identical "!", "?" or "." down to three, collapse whitespace and strip the ends."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    text = text.translate(_PLAIN)
    text = _LONG_RUN.sub(r"\1\1\1", text)
    return _SPACES.sub(" ", text).strip()


def strip_tags(text: str) -> str:
    """Replace HTML-like tags with a space, keeping the text between them."""
    return _TAG.sub(" ", text)


def is_blank(text: str) -> bool:
    """True when nothing is left of the text once it has been scrubbed."""
    return not scrub(text)
