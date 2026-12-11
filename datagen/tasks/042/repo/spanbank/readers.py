"""Corpus readers: one interface over annotated corpora stored in different ways."""

from abc import ABC, abstractmethod
from typing import Dict, Iterator, List, Tuple

# (doc_id, label, start, end, annotator); offsets are character positions, end exclusive.
Annotation = Tuple[str, str, int, int, str]


class CorpusReader(ABC):
    """Read-only view of the documents and span annotations of a corpus."""

    @abstractmethod
    def doc_ids(self) -> List[str]:
        """Return the ids of every document, in corpus order."""

    @abstractmethod
    def text(self, doc_id: str) -> str:
        """Return the raw text of a document; annotation offsets index into this string."""

    @abstractmethod
    def annotations(self) -> Iterator[Annotation]:
        """Yield every span annotation of the corpus as a (doc_id, label, start, end, annotator) tuple.

        start and end are character offsets into text(doc_id); end is exclusive.
        """

    def __len__(self) -> int:
        return len(self.doc_ids())


class MemoryReader(CorpusReader):
    """A corpus kept in memory and filled document by document."""

    def __init__(self) -> None:
        self._texts: Dict[str, str] = {}
        self._spans: List[Annotation] = []

    def add_document(self, doc_id: str, text: str) -> None:
        """Register the text of a new document; ids must be unique."""
        if doc_id in self._texts:
            raise ValueError(f"duplicate document id {doc_id!r}")
        self._texts[doc_id] = text

    def annotate(self, doc_id: str, annotator: str, start: int, end: int, label: str) -> None:
        """Record that `annotator` gave `label` to text[start:end] of a document."""
        text = self._texts[doc_id]
        if not 0 <= start < end <= len(text):
            raise ValueError(f"offsets {start}-{end} are outside document {doc_id!r}")
        self._spans.append((doc_id, label, start, end, annotator))

    def doc_ids(self) -> List[str]:
        return list(self._texts)

    def text(self, doc_id: str) -> str:
        return self._texts[doc_id]

    def annotations(self) -> Iterator[Annotation]:
        return iter(self._spans)


class StandoffReader(CorpusReader):
    """Reads brat-style standoff annotation files, all produced by a single annotator."""

    def __init__(self, annotator: str) -> None:
        self.annotator = annotator
        self._texts: Dict[str, str] = {}
        self._spans: List[Annotation] = []

    def load(self, doc_id: str, text: str, standoff: str) -> None:
        """Add a document from its text and the content of its .ann file.

        Only text-bound lines ('T<n>', tab, '<label> <start> <end>', tab, covered text) are read;
        a discontinuous span keeps its first fragment, and relations and notes are skipped.
        """
        self._texts[doc_id] = text
        for line in standoff.splitlines():
            if not line.startswith("T"):
                continue
            _, info, _covered = line.split("\t", 2)
            label, offsets = info.split(" ", 1)
            start, end = offsets.split(";")[0].split()
            self._spans.append((doc_id, label, int(start), int(end), self.annotator))

    def doc_ids(self) -> List[str]:
        return list(self._texts)

    def text(self, doc_id: str) -> str:
        return self._texts[doc_id]

    def annotations(self) -> Iterator[Annotation]:
        return iter(self._spans)
