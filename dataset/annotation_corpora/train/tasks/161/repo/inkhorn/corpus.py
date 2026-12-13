"""Token-level annotation layers and a reader for the two-column export format."""

from dataclasses import dataclass, field
from typing import Iterable, List

from inkhorn.errors import FormatError


@dataclass
class Layer:
    """One annotator's raw tags for one document, aligned with its words."""

    doc_id: str
    annotator: str
    words: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.words)


def read_layer(lines: Iterable[str], doc_id: str, annotator: str) -> Layer:
    """Parse 'word<TAB>tag' lines into a Layer; blank lines and '#' comments are skipped."""
    layer = Layer(doc_id=doc_id, annotator=annotator)
    for number, line in enumerate(lines, start=1):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise FormatError(f"line {number}: expected 2 tab-separated columns, got {len(parts)}")
        layer.words.append(parts[0])
        layer.tags.append(parts[1])
    return layer
