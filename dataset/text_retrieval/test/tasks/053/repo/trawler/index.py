"""In-memory inverted index with BM25 term weighting."""

import math
from collections import defaultdict
from typing import Dict, Iterator

from trawler.analysis import analyze
from trawler.settings import BM25_B, BM25_K1


class InvertedIndex:
    """Maps analyzed terms to the documents that contain them and how often."""

    def __init__(self) -> None:
        self._postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        self._lengths: Dict[str, int] = {}

    def add(self, doc_id: str, text: str) -> None:
        """Analyze and index a document; adding an existing id replaces its text."""
        if doc_id in self._lengths:
            self.remove(doc_id)
        terms = analyze(text)
        self._lengths[doc_id] = len(terms)
        for term in terms:
            bucket = self._postings[term]
            bucket[doc_id] = bucket.get(doc_id, 0) + 1

    def remove(self, doc_id: str) -> None:
        """Drop a document and every posting that points to it."""
        if self._lengths.pop(doc_id, None) is None:
            return
        for term in list(self._postings):
            bucket = self._postings[term]
            bucket.pop(doc_id, None)
            if not bucket:
                del self._postings[term]

    def __len__(self) -> int:
        return len(self._lengths)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._lengths

    @property
    def average_length(self) -> float:
        """Mean number of analyzed terms per document (0.0 for an empty index)."""
        if not self._lengths:
            return 0.0
        return sum(self._lengths.values()) / len(self._lengths)

    def document_frequency(self, term: str) -> int:
        """Number of documents that contain an already analyzed term."""
        return len(self._postings.get(term, {}))

    def idf(self, term: str) -> float:
        """Smoothed inverse document frequency, ln(1 + (N - df + 0.5) / (df + 0.5))."""
        n_docs = len(self._lengths)
        df = self.document_frequency(term)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def bm25_scores(self, term: str) -> Dict[str, float]:
        """BM25 contribution of one already analyzed term to every document that contains
        it, keyed by document id. Unknown terms give an empty dict."""
        bucket = self._postings.get(term)
        if not bucket:
            return {}
        idf = self.idf(term)
        avg = self.average_length
        scores = {}
        for doc_id, tf in bucket.items():
            norm = 1.0 - BM25_B + BM25_B * self._lengths[doc_id] / avg
            scores[doc_id] = idf * tf * (BM25_K1 + 1.0) / (tf + BM25_K1 * norm)
        return scores

    def vocabulary(self) -> Iterator[str]:
        """Iterate over the indexed terms in alphabetical order."""
        return iter(sorted(self._postings))
