"""Term analysis shared by indexing and querying."""

import re
from typing import List

_TOKEN = re.compile(r"[A-Za-z0-9']+")
_EDGE_PUNCTUATION = ".,;:!?\"()[]{}-"


def analyze_term(raw: str) -> str:
    """Normalize one term the way the index stores it.

    Lower-cases, removes apostrophes and surrounding punctuation, then folds plurals:
    a final 'ies' becomes 'y' (stories -> story) and a final 's' is dropped unless the
    term ends in 'ss' or 'us' or has 3 letters or fewer. Punctuation-only input gives ''.
    """
    term = raw.strip().lower().replace("'", "").strip(_EDGE_PUNCTUATION)
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 3 and term.endswith("s") and not term.endswith(("ss", "us")):
        return term[:-1]
    return term


def tokenize(text: str) -> List[str]:
    """Split text into analyzed terms, dropping empty ones."""
    return [term for term in (analyze_term(m) for m in _TOKEN.findall(text)) if term]
