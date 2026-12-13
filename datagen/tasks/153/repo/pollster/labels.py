"""Label vocabulary: canonical spellings, the abstention marker and integer ids."""

import re
from typing import Dict, Iterable, List

# Prediction written by a classifier that declines to choose a label.
ABSTAIN = "<abstain>"

_SEPARATOR_RUN = re.compile(r"[\s_\-]+")


def canonical_label(raw: str) -> str:
    """Return the canonical spelling of a label.

    Surrounding whitespace is trimmed, letters are lower-cased and every run of
    spaces, hyphens or underscores becomes a single underscore.
    """
    return _SEPARATOR_RUN.sub("_", raw.strip().lower())


class LabelEncoder:
    """Maps canonical labels to dense integer ids, in first-seen order."""

    def __init__(self) -> None:
        self._ids: Dict[str, int] = {}
        self._labels: List[str] = []

    def fit(self, labels: Iterable[str]) -> "LabelEncoder":
        """Register every label not seen before; abstentions are never registered."""
        for raw in labels:
            label = canonical_label(raw)
            if label != ABSTAIN and label not in self._ids:
                self._ids[label] = len(self._labels)
                self._labels.append(label)
        return self

    def encode(self, labels: Iterable[str]) -> List[int]:
        """Integer ids of the labels; an unknown label raises KeyError."""
        return [self._ids[canonical_label(raw)] for raw in labels]

    def decode(self, ids: Iterable[int]) -> List[str]:
        """Canonical labels of the integer ids."""
        return [self._labels[i] for i in ids]

    @property
    def classes(self) -> List[str]:
        """Known labels ordered by id."""
        return list(self._labels)

    def __len__(self) -> int:
        return len(self._labels)
