"""Checks shared by everything that writes terms to, or looks terms up in, a segment."""

import unicodedata

MAX_TERM_BYTES = 255  # a term's byte length is stored in one unsigned byte
MAX_DOC_ID = 0xFFFFFFFF


class TermError(ValueError):
    """An invalid index term; `code` is a stable identifier that callers and tests match on."""

    def __init__(self, code: str, term: str, reason: str) -> None:
        super().__init__(f"{code}: {reason} ({term!r})")
        self.code = code
        self.term = term


class SegmentError(Exception):
    """Raised when serialized segment bytes are malformed; `code` identifies the problem."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(f"{code}: {reason}")
        self.code = code


def validate_term(term: str) -> str:
    """Return the case-folded, NFC-normalized form of `term`, or raise TermError.

    Codes: "T001" when the term is empty or only whitespace, "T002" when it contains
    whitespace, "T003" when its UTF-8 encoding is longer than MAX_TERM_BYTES bytes.
    """
    if not term or term.isspace():
        raise TermError("T001", term, "empty term")
    if any(ch.isspace() for ch in term):
        raise TermError("T002", term, "term contains whitespace")
    folded = unicodedata.normalize("NFC", term.casefold())
    if len(folded.encode("utf-8")) > MAX_TERM_BYTES:
        raise TermError("T003", term, f"term longer than {MAX_TERM_BYTES} bytes")
    return folded


def validate_doc_id(doc_id: int) -> int:
    """Return `doc_id` unchanged if it fits an unsigned 32-bit field, else raise ValueError."""
    if not isinstance(doc_id, int) or not 0 <= doc_id <= MAX_DOC_ID:
        raise ValueError(f"document id {doc_id!r} does not fit in 32 bits")
    return doc_id
