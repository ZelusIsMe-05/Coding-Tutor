"""Mapping between class labels and the integer indices used inside models."""

from typing import Dict, Iterable, List, Sequence


class UnknownLabelError(KeyError):
    """Raised when a label or an index is not known to an encoder."""


class LabelEncoder:
    """Bidirectional mapping between string labels and contiguous indices 0..n-1."""

    def __init__(self) -> None:
        self._index: Dict[str, int] = {}
        self._labels: List[str] = []

    @classmethod
    def fit(cls, labels: Iterable[str]) -> "LabelEncoder":
        """Build an encoder over the distinct labels, indexed in sorted order."""
        encoder = cls()
        for label in sorted(set(labels)):
            encoder._append(label)
        return encoder

    @classmethod
    def from_classes(cls, classes: Sequence[str]) -> "LabelEncoder":
        """Rebuild an encoder whose index i is classes[i], keeping the given order.

        Raises ValueError if a label appears twice.
        """
        encoder = cls()
        for label in classes:
            if label in encoder._index:
                raise ValueError(f"duplicate label {label!r}")
            encoder._append(label)
        return encoder

    def _append(self, label: str) -> None:
        self._index[label] = len(self._labels)
        self._labels.append(label)

    def encode(self, label: str) -> int:
        """Return the index of a label."""
        try:
            return self._index[label]
        except KeyError:
            raise UnknownLabelError(label) from None

    def decode(self, index: int) -> str:
        """Return the label stored at an index."""
        if not 0 <= index < len(self._labels):
            raise UnknownLabelError(index)
        return self._labels[index]

    def labels(self) -> List[str]:
        """Return all labels in index order."""
        return list(self._labels)

    def __len__(self) -> int:
        return len(self._labels)
