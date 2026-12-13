"""Exception types raised by cubby classifiers."""

from typing import Iterable


class CubbyError(Exception):
    """Base class for every error raised by cubby."""


class UnknownLabelError(CubbyError):
    """Raised when data names one or more labels the classifier was not built with.

    The offending labels are available, sorted, as the ``labels`` attribute.
    """

    def __init__(self, labels: Iterable[str]) -> None:
        self.labels = sorted(labels)
        super().__init__("unknown label(s): " + ", ".join(self.labels))


class EmptyModelError(CubbyError):
    """Raised when a classifier is asked to predict before it has seen any document."""
