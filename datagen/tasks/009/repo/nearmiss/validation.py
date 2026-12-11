"""Validation and folding of names before they are stored or looked up."""

import unicodedata
from typing import Dict, Iterable, List

MAX_TERM_LENGTH = 40
_DROPPED_MARKS = "'’-"

ERROR_CODES = ("empty", "too-long", "bad-char")


class TermError(ValueError):
    """A name failed validation; `code` tells which rule it broke."""

    def __init__(self, code: str, term: str) -> None:
        super().__init__(f"{code}: {term!r}")
        self.code = code
        self.term = term


def fold(raw: str) -> str:
    """Case-fold a string and strip its accents, keeping every other character."""
    decomposed = unicodedata.normalize("NFKD", raw.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def validate_term(raw: str) -> str:
    """Return the canonical form of a name, or raise TermError.

    The name is folded, apostrophes and hyphens are dropped and runs of spaces collapsed.
    Codes: "empty" (nothing left), "too-long" (over MAX_TERM_LENGTH), "bad-char" (not a letter or space).
    """
    text = fold(raw)
    for mark in _DROPPED_MARKS:
        text = text.replace(mark, "")
    text = " ".join(text.split())
    if not text:
        raise TermError("empty", raw)
    if len(text) > MAX_TERM_LENGTH:
        raise TermError("too-long", raw)
    if any(not (ch.isalpha() or ch == " ") for ch in text):
        raise TermError("bad-char", raw)
    return text


def triage(raws: Iterable[str]) -> Dict[str, List[str]]:
    """Group the invalid names of a batch by error code; valid names are left out."""
    rejected: Dict[str, List[str]] = {code: [] for code in ERROR_CODES}
    for raw in raws:
        try:
            validate_term(raw)
        except TermError as error:
            rejected[error.code].append(raw)
    return {code: names for code, names in rejected.items() if names}
