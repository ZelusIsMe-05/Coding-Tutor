"""Readers for exported annotation layers.

The export tool writes one row per annotation: the raw tag and the start and
end (exclusive) of the annotated stretch of the document. Concrete readers
only know how to pull those rows out of their file format; turning rows into
usable spans is shared by every reader.
"""

import json
from abc import ABC, abstractmethod
from typing import Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from marginalia.offsets import byte_to_char, char_to_byte
from marginalia.tagsets import CONLL

RawRow = Tuple[str, int, int]
Span = Tuple[int, int, str, str]


class LayerReader(ABC):
    """Base class for readers of one annotation layer over one document."""

    def __init__(self, text: str, tagset: Optional[Mapping[str, str]] = None) -> None:
        self._text = text
        self._tagset: Dict[str, str] = dict(CONLL if tagset is None else tagset)

    @abstractmethod
    def _rows(self) -> Iterator[RawRow]:
        """Yield the layer's raw (tag, start, end) rows; start and end are UTF-8 byte offsets."""

    def materialize(self, keep: Optional[Iterable[str]] = None) -> List[Span]:
        """
        Turns the raw rows of the layer into character-level spans over the document. The raw tag of every row is translated into its canonical label with the reader's tag set, and rows whose tag the tag set does not know are left out. The offsets written by the export tool are converted into positions in the document string before the covered text is cut out, so spans are exact on non-ASCII documents too. When `keep` is given, only spans whose canonical label is in it are returned. A row whose end comes before its start raises ValueError, and so does an offset that is out of range or does not fall on a character boundary. Spans are sorted by start, then end, then label.

        Input-Output Arguments
        :param self: LayerReader. A reader that holds the document text and the tag set and knows how to produce the raw rows of its file format.
        :param keep: Iterable of str, optional. Canonical labels to keep. Defaults to None, which keeps every label.
        :return: List of (int, int, str, str). One (start, end, label, covered_text) tuple per span, with character offsets and an exclusive end.
        """
        wanted = None if keep is None else set(keep)
        spans = []
        for tag, start_byte, end_byte in self._rows():
            label = self._tagset.get(tag)
            if label is None or (wanted is not None and label not in wanted):
                continue
            start = byte_to_char(self._text, start_byte)
            end = byte_to_char(self._text, end_byte)
            if end < start:
                raise ValueError(f"span {start_byte}..{end_byte} ends before it starts")
            spans.append((start, end, label, self._text[start:end]))
        spans.sort()
        return spans

    def label_counts(self) -> Dict[str, int]:
        """Count the layer's spans per canonical label."""
        counts: Dict[str, int] = {}
        for _, _, label, _ in self.materialize():
            counts[label] = counts.get(label, 0) + 1
        return counts


class TsvLayerReader(LayerReader):
    """Reads 'tag<TAB>start<TAB>end' lines; blank lines and lines starting with '#' are skipped."""

    def __init__(self, text: str, lines: Iterable[str], tagset: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(text, tagset)
        self._lines = list(lines)

    def _rows(self) -> Iterator[RawRow]:
        for number, line in enumerate(self._lines, start=1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 3:
                raise ValueError(f"line {number}: expected 3 tab-separated fields, got {len(fields)}")
            tag, start, end = fields
            yield tag, int(start), int(end)


class JsonLayerReader(LayerReader):
    """Reads a JSON array of objects with the keys 'tag', 'begin' and 'end'."""

    def __init__(self, text: str, payload: str, tagset: Optional[Mapping[str, str]] = None) -> None:
        super().__init__(text, tagset)
        self._records = json.loads(payload)

    def _rows(self) -> Iterator[RawRow]:
        for record in self._records:
            yield record["tag"], int(record["begin"]), int(record["end"])


def to_tsv_lines(spans: Iterable[Span], text: str) -> List[str]:
    """Render character spans back into export lines, using each span's label as its tag."""
    return [
        f"{label}\t{char_to_byte(text, start)}\t{char_to_byte(text, end)}"
        for start, end, label, _ in spans
    ]
