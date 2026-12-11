"""Normalization of raw tokens before they are looked up or compared."""

import re
import unicodedata

_STRETCHED = re.compile(r"(\w)\1{2,}")


def fold_token(token: str) -> str:
    """NFKC-normalize and case-fold a token, then squeeze any character repeated three
    or more times in a row down to two (``Sooo`` -> ``soo``)."""
    folded = unicodedata.normalize("NFKC", token).casefold()
    return _STRETCHED.sub(r"\1\1", folded)


def is_wordlike(token: str) -> bool:
    """True if the token contains at least one letter or digit."""
    return any(ch.isalnum() for ch in token)


def strip_invisible(text: str) -> str:
    """Remove control and format characters (zero-width spaces, BOMs) but keep newlines and tabs."""
    return "".join(
        ch for ch in text if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf")
    )
