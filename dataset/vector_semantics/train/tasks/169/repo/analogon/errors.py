"""Exceptions raised by analogon."""


class AnalogonError(Exception):
    """Base class for every analogon error."""


class NoKnownWords(AnalogonError, LookupError):
    """Raised when not a single word of a query phrase is in the vector store."""

    def __init__(self, phrase: str) -> None:
        super().__init__(f"no word of {phrase!r} is in the vocabulary")
        self.phrase = phrase


class DimensionMismatch(AnalogonError, ValueError):
    """Raised when a vector does not have the dimension of the store it is added to."""
