"""Label normalization and integer encoding for classifier targets."""

from typing import Dict, Iterable, List

from pigeonhole.errors import UnknownLabelError


def canonical_label(raw: str) -> str:
    """Strip and lower-case a label, turning inner spaces and hyphens into underscores.

    "Sci-Fi", " sci fi " and "SCI_FI" all become "sci_fi".
    """
    cleaned = raw.strip().lower().replace("-", " ")
    return "_".join(cleaned.split())


class LabelEncoder:
    """Maps canonical labels to dense integer ids in first-seen order."""

    def __init__(self, labels: Iterable[str] = ()) -> None:
        self._ids: Dict[str, int] = {}
        self._frozen = False
        for label in labels:
            self.encode(label)

    @property
    def frozen(self) -> bool:
        """When True, encoding an unseen label raises instead of adding it."""
        return self._frozen

    @frozen.setter
    def frozen(self, value: bool) -> None:
        self._frozen = bool(value)

    @property
    def classes(self) -> List[str]:
        """Canonical labels ordered by their id."""
        return list(self._ids)

    def encode(self, raw: str) -> int:
        """Return the id of a label, registering it first unless the encoder is frozen."""
        label = canonical_label(raw)
        if label not in self._ids:
            if self._frozen:
                raise UnknownLabelError(label)
            self._ids[label] = len(self._ids)
        return self._ids[label]

    def decode(self, label_id: int) -> str:
        """Return the canonical label that has the given id."""
        return self.classes[label_id]
