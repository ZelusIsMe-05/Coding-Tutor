"""Exceptions raised by gramvault."""


class GramvaultError(Exception):
    """Base class for every gramvault error."""


class ModelFormatError(GramvaultError, ValueError):
    """A serialized model is truncated, corrupt or uses an unknown smoothing code."""
