"""In-memory inverted index with BM25-ranked lookups."""

import math
from collections import Counter
from typing import Dict, FrozenSet, Iterable, List, Sequence, Set

from lantern.textproc import terms_of
from lantern.weighting import bm25_weight


class Hit:
    """A scored document for one query. Hits for the same document can be added together."""

    __slots__ = ("doc_id", "score", "terms")

    def __init__(self, doc_id: str, score: float, terms: Iterable[str] = ()) -> None:
        self.doc_id = doc_id
        self.score = score
        self.terms: FrozenSet[str] = frozenset(terms)

    def __add__(self, other: "Hit") -> "Hit":
        """Combine two hits of the same document: scores add up, matched terms are united."""
        if not isinstance(other, Hit):
            return NotImplemented
        if other.doc_id != self.doc_id:
            raise ValueError(f"cannot add hits of {self.doc_id!r} and {other.doc_id!r}")
        return Hit(self.doc_id, self.score + other.score, self.terms | other.terms)

    def __lt__(self, other: "Hit") -> bool:
        """A hit sorts before another when it ranks higher: bigger score, then smaller doc id."""
        if not isinstance(other, Hit):
            return NotImplemented
        return (-self.score, self.doc_id) < (-other.score, other.doc_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Hit):
            return NotImplemented
        return (self.doc_id == other.doc_id and self.terms == other.terms
                and math.isclose(self.score, other.score, rel_tol=1e-9))

    __hash__ = None  # equality is approximate, so hits are not hashable

    def __repr__(self) -> str:
        return f"Hit({self.doc_id!r}, {self.score:.4f}, {sorted(self.terms)})"


class InvertedIndex:
    """Maps analyzed terms to the documents containing them, with per-document counts."""

    def __init__(self) -> None:
        self._postings: Dict[str, Dict[str, int]] = {}
        self._doc_lengths: Dict[str, int] = {}

    def add(self, doc_id: str, text: str) -> None:
        """Index a document; adding an id that is already indexed replaces it."""
        if doc_id in self._doc_lengths:
            self.remove(doc_id)
        terms = terms_of(text)
        self._doc_lengths[doc_id] = len(terms)
        for term, count in Counter(terms).items():
            self._postings.setdefault(term, {})[doc_id] = count

    def remove(self, doc_id: str) -> bool:
        """Drop a document from the index. Return False if it was not indexed."""
        if self._doc_lengths.pop(doc_id, None) is None:
            return False
        for term in list(self._postings):
            docs = self._postings[term]
            docs.pop(doc_id, None)
            if not docs:
                del self._postings[term]
        return True

    def __len__(self) -> int:
        return len(self._doc_lengths)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._doc_lengths

    def document_frequency(self, term: str) -> int:
        """Number of indexed documents that contain the term."""
        return len(self._postings.get(term, ()))

    def vocabulary(self) -> Set[str]:
        """All terms that occur in at least one indexed document."""
        return set(self._postings)

    def top_documents(self, terms: Sequence[str], k: int = 10) -> List[Hit]:
        """
        Ranks the indexed documents against a list of already-analyzed query terms and returns the best ones. Every document that contains at least one query term gets exactly one hit. Its score is the sum, over the distinct query terms the document contains, of the project's BM25 term weight, computed from the term's count in that document, the number of documents that contain the term, the document's length, the average document length and the number of indexed documents. A term repeated in the query counts once and terms that are not in the index are ignored. Each hit also records which query terms it matched. Hits are returned best first in the order defined by hit comparison (higher score first, ties broken by document id). An empty index or a query without any indexed term gives an empty list.

        Input-Output Arguments
        :param self: InvertedIndex. The index that holds the postings and the length of every document.
        :param terms: Sequence[str]. Query terms, already analyzed the same way as indexed text.
        :param k: int, optional. Maximum number of hits to return. Must be at least 1, otherwise ValueError is raised. Defaults to 10.
        :return: List[Hit]. At most k hits, best first.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        n_docs = len(self._doc_lengths)
        if n_docs == 0:
            return []
        avg_len = sum(self._doc_lengths.values()) / n_docs
        merged: Dict[str, Hit] = {}
        for term in dict.fromkeys(terms):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            for doc_id, tf in postings.items():
                weight = bm25_weight(tf, df, self._doc_lengths[doc_id], avg_len, n_docs)
                hit = Hit(doc_id, weight, frozenset({term}))
                merged[doc_id] = merged[doc_id] + hit if doc_id in merged else hit
        return sorted(merged.values())[:k]

    def search(self, text: str, k: int = 10) -> List[Hit]:
        """Analyze free text like an indexed document and return the best hits for it."""
        return self.top_documents(terms_of(text), k)

    def explain(self, doc_id: str, text: str) -> Dict[str, float]:
        """Per-term contribution to the score of one document for a free-text query."""
        n_docs = len(self._doc_lengths)
        if doc_id not in self._doc_lengths:
            raise KeyError(doc_id)
        avg_len = sum(self._doc_lengths.values()) / n_docs
        contributions = {}
        for term in dict.fromkeys(terms_of(text)):
            postings = self._postings.get(term, {})
            if doc_id in postings:
                contributions[term] = bm25_weight(postings[doc_id], len(postings),
                                                  self._doc_lengths[doc_id], avg_len, n_docs)
        return contributions
