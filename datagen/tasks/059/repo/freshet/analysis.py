"""Tokenization and term folding shared by indexing and querying."""

import re
import unicodedata
from typing import List

_WORD = re.compile(r"\w+")


def fold(token: str) -> str:
    """Case-fold a token and strip accents, so 'Café' and 'CAFE' both become 'cafe'."""
    decomposed = unicodedata.normalize("NFKD", token.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def terms(text: str) -> List[str]:
    """Split text into word tokens and fold each one."""
    return [fold(word) for word in _WORD.findall(text)]
