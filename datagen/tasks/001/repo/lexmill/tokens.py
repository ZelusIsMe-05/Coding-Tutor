"""Token record shared by every lexmill component."""

from dataclasses import dataclass
from typing import Dict, Union


@dataclass(frozen=True)
class Token:
    """One token: its surface text, half-open [start, end) span in editor offsets, and its kind."""

    text: str
    start: int
    end: int
    kind: str

    @property
    def width(self) -> int:
        """Span width in editor offset units."""
        return self.end - self.start

    def overlaps(self, other: "Token") -> bool:
        """True if the two spans share at least one offset unit."""
        return self.start < other.end and other.start < self.end

    def to_json(self) -> Dict[str, Union[str, int]]:
        """Serialize to the dict layout the annotation editor loads."""
        return {"text": self.text, "start": self.start, "end": self.end, "kind": self.kind}
