"""Tokenization used by every metric in redpen."""

import re
import unicodedata
from typing import List

_TOKEN = re.compile(r"\w+|[^\w\s]")


def split_tokens(text: str) -> List[str]:
    """NFKC-normalize and lower-case the text, then split it into words and single punctuation marks.

    'Hello, world!' becomes ['hello', ',', 'world', '!'].
    """
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).lower())


def join_tokens(tokens: List[str]) -> str:
    """Join tokens with single spaces (no detokenization rules)."""
    return " ".join(tokens)
