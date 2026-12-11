"""Exceptions raised by pigeonhole."""


class PigeonholeError(Exception):
    """Base class for every error raised by pigeonhole."""


class SparseLabelError(PigeonholeError, ValueError):
    """Raised when a label has too few examples to be split between train and test.

    The offending canonical label and its example count are kept on the exception.
    """

    def __init__(self, label: str, count: int) -> None:
        super().__init__(f"label {label!r} has only {count} example(s)")
        self.label = label
        self.count = count


class UnknownLabelError(PigeonholeError, KeyError):
    """Raised when a frozen label encoder meets a label it was not fitted on."""
