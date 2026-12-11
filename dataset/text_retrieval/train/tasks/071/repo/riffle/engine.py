"""Okapi BM25 search over an in-memory inverted index, with impression tracking."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

STOPWORDS = frozenset(
    {"a", "an", "and", "are", "for", "in", "is", "of", "on", "or", "the", "to", "with"}
)
_TOKEN = re.compile(r"[a-z0-9]+")


def analyze(text: str) -> List[str]:
    """Lower-case, split on non-alphanumerics, drop stop words and fold plurals ("farms" -> "farm")."""
    terms = []
    for word in _TOKEN.findall(text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        terms.append(word)
    return terms


@dataclass(frozen=True)
class CollectionStats:
    """Size figures for the indexed collection."""

    documents: int
    vocabulary: int
    average_length: float


@dataclass
class SearchEngine:
    """BM25 ranking over an in-memory inverted index.

    Besides the index, the engine keeps a tally of how many times each document
    has been shown in search results during the current session.
    """

    k1: float = 1.2
    b: float = 0.75
    _postings: Dict[str, Dict[str, int]] = field(default_factory=dict, init=False, repr=False)
    _lengths: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _shown: Counter = field(default_factory=Counter, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must lie between 0 and 1")

    def add(self, doc_id: str, text: str) -> None:
        """Index a document; adding an existing id replaces its previous text."""
        if doc_id in self._lengths:
            self.remove(doc_id)
        terms = analyze(text)
        self._lengths[doc_id] = len(terms)
        for term, tf in Counter(terms).items():
            self._postings.setdefault(term, {})[doc_id] = tf

    def remove(self, doc_id: str) -> None:
        """Drop a document and its impression tally; unknown ids are ignored."""
        if self._lengths.pop(doc_id, None) is None:
            return
        self._shown.pop(doc_id, None)
        for term in list(self._postings):
            docs = self._postings[term]
            docs.pop(doc_id, None)
            if not docs:
                del self._postings[term]

    def __len__(self) -> int:
        return len(self._lengths)

    def _idf(self, term: str) -> float:
        """BM25 inverse document frequency, kept positive: ln(1 + (N - df + 0.5) / (df + 0.5))."""
        df = len(self._postings.get(term, {}))
        n = len(self._lengths)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str) -> Dict[str, float]:
        """BM25 score of every document that contains at least one query term.

        The query is analyzed like the documents, and a repeated query term counts once.
        """
        if not self._lengths:
            return {}
        avg_len = sum(self._lengths.values()) / len(self._lengths)
        scores: Dict[str, float] = {}
        for term in set(analyze(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_id, tf in postings.items():
                norm = tf + self.k1 * (1.0 - self.b + self.b * self._lengths[doc_id] / avg_len)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (self.k1 + 1.0) / norm
        return scores

    def search(self, query: str, k: int = 3) -> List[Tuple[str, float]]:
        """
        Returns the k documents that best match a query as (document id, BM25 score) pairs, best first. The query is analyzed the same way as the indexed documents. Documents with equal scores are ordered so that the ones shown fewer times so far in this session come first, and remaining ties go by document id. Every document returned counts as shown once more for the engine's impression tally; documents that matched but fell outside the top k are not counted. A query that matches nothing returns an empty list and records nothing. Raises ValueError if k is not positive.

        Input-Output Arguments
        :param self: SearchEngine. The engine holding the inverted index, the BM25 parameters and the impression tally.
        :param query: str. Free-text query typed by the user.
        :param k: int, optional. Maximum number of results to return. Must be positive. Defaults to 3.
        :return: List[Tuple[str, float]]. The top results with their scores, best first.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        scores = self.score(query)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], self._shown[item[0]], item[0]))
        top = ranked[:k]
        for doc_id, _ in top:
            self._shown[doc_id] += 1
        return top

    def times_shown(self, doc_id: str) -> int:
        """How many search results so far in this session have included the document."""
        return self._shown[doc_id]

    def new_session(self) -> None:
        """Forget every impression, e.g. when a new visitor starts searching."""
        self._shown.clear()

    def stats(self) -> CollectionStats:
        """Number of documents, number of distinct terms and mean document length."""
        n = len(self._lengths)
        average = sum(self._lengths.values()) / n if n else 0.0
        return CollectionStats(documents=n, vocabulary=len(self._postings), average_length=average)
