"""Exceptions raised by shelfmark."""


class ShelfmarkError(Exception):
    """Base class for every error the service reports back to clients."""


class UnknownModel(ShelfmarkError, LookupError):
    """A model reference names no registered model, or a version that does not exist."""


class MalformedRequest(ShelfmarkError, ValueError):
    """A request body is not valid JSON or lacks a required field."""
