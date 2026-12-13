"""Exceptions raised by inkhorn."""


class InkhornError(Exception):
    """Base class for every error raised by inkhorn."""


class AlignmentError(InkhornError):
    """Two annotation layers cannot be compared token by token."""


class FormatError(InkhornError):
    """A line of an exported layer does not follow the expected column layout."""
