"""Exceptions raised by punctum."""


class PunctumError(Exception):
    """Base class for every error raised by punctum."""


class OffsetError(PunctumError):
    """Raised when a single character offset lies outside the document text.

    Built from the offending offset and the length of the text.
    """

    def __init__(self, offset: int, length: int) -> None:
        super().__init__(f"offset {offset} is outside the text (length {length})")
        self.offset = offset
        self.length = length


class AtomicSplitError(PunctumError):
    """Raised when a character span would cut an atomic token (URL, e-mail, handle) in two.

    Built from the text of the atomic token and the span boundary that falls
    strictly inside it; both are kept as the ``token`` and ``offset`` attributes.
    """

    def __init__(self, token: str, offset: int) -> None:
        super().__init__(f"offset {offset} would split the atomic token {token!r}")
        self.token = token
        self.offset = offset
