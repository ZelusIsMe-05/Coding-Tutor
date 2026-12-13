"""Exceptions raised by bagful when a model cannot be trained or applied."""

from typing import Sequence


class BagfulError(Exception):
    """Base class for every error raised on purpose by bagful."""


class TrainingError(BagfulError):
    """The training data cannot produce a usable model."""


class EmptyClassError(TrainingError):
    """
    A class that the caller asked for has no training document at all.

    Build it as EmptyClassError(label); the offending class name is kept in the
    `label` attribute so callers can report or drop it.
    """

    def __init__(self, label: str) -> None:
        super().__init__(f"class {label!r} has no training documents")
        self.label = label


class EmptyVocabularyError(TrainingError):
    """Every training document was empty, so there is no feature to learn."""


class ModelMismatchError(BagfulError):
    """
    Two models (or a model and a feature table) were built over different label sets.

    The labels of each side are kept in `left` and `right`.
    """

    def __init__(self, left: Sequence[str], right: Sequence[str]) -> None:
        super().__init__(f"label sets differ: {sorted(left)} vs {sorted(right)}")
        self.left = tuple(left)
        self.right = tuple(right)
