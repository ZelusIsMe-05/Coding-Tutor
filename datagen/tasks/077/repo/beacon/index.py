"""In-memory inverted index mapping analyzed terms to per-document term frequencies."""

from collections import Counter
from typing import Dict, List, Mapping

from beacon.analysis import analyze


class InvertedIndex:
    """Maps each analyzed term to the documents that contain it and how often."""

    def __init__(self) -> None:
        self._postings: Dict[str, Dict[str, int]] = {}
        self._lengths: Dict[str, int] = {}

    @classmethod
    def from_docs(cls, docs: Mapping[str, str]) -> "InvertedIndex":
        """Build an index from a {doc_id: text} mapping."""
        index = cls()
        for doc_id, text in docs.items():
            index.add(doc_id, text)
        return index

    def add(self, doc_id: str, text: str) -> None:
        """Analyze and index one document; adding the same id twice raises ValueError."""
        if doc_id in self._lengths:
            raise ValueError(f"document {doc_id!r} is already indexed")
        terms = analyze(text)
        self._lengths[doc_id] = len(terms)
        for term, count in Counter(terms).items():
            self._postings.setdefault(term, {})[doc_id] = count

    @property
    def doc_count(self) -> int:
        """Number of indexed documents."""
        return len(self._lengths)

    def postings(self, term: str) -> Dict[str, int]:
        """Copy of {doc_id: term frequency} for an already analyzed term; empty if the term is unknown."""
        return dict(self._postings.get(term, {}))

    def doc_length(self, doc_id: str) -> int:
        """Number of analyzed terms in a document."""
        return self._lengths[doc_id]

    def vocabulary(self) -> List[str]:
        """All indexed terms, sorted."""
        return sorted(self._postings)
