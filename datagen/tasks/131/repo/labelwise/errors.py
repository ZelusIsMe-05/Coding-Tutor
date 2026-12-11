"""Exceptions raised by labelwise."""


class LabelwiseError(Exception):
    """Base class for every error raised by labelwise."""


class TrainingDataError(LabelwiseError):
    """Raised when training texts and labels are empty or have different lengths."""


class EmptyDocumentError(LabelwiseError):
    """Raised when a document contains no word the model knows, so it cannot be classified."""

    def __init__(self, text: str) -> None:
        super().__init__(f"no known word in document: {text!r}")
        self.text = text
