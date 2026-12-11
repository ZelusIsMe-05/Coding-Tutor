"""Label encoding shared by the classifiers and the evaluation code."""

from typing import Dict, Iterable, List, Tuple


class LabelEncoder:
    """Assigns contiguous integer ids to class labels in first-seen order."""

    def __init__(self, labels: Iterable[str] = ()) -> None:
        self._ids: Dict[str, int] = {}
        self._labels: List[str] = []
        self.fit(labels)

    def fit(self, labels: Iterable[str]) -> "LabelEncoder":
        """Register labels; known labels keep their id and new ones are appended."""
        for label in labels:
            if label not in self._ids:
                self._ids[label] = len(self._labels)
                self._labels.append(label)
        return self

    def encode(self, label: str) -> int:
        """Return the id of a known label; unknown labels raise KeyError."""
        return self._ids[label]

    def decode(self, index: int) -> str:
        """Return the label that owns an id; unknown ids raise IndexError."""
        if not 0 <= index < len(self._labels):
            raise IndexError(f"no label with id {index}")
        return self._labels[index]

    def encode_all(self, labels: Iterable[str]) -> List[int]:
        """Encode a sequence of labels, keeping their order."""
        return [self.encode(label) for label in labels]

    @property
    def classes(self) -> Tuple[str, ...]:
        """All registered labels, ordered by id."""
        return tuple(self._labels)

    def __len__(self) -> int:
        return len(self._labels)

    def __contains__(self, label: object) -> bool:
        return label in self._ids
