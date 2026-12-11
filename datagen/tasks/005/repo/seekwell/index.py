"""In-memory inverted index with term-at-a-time TF-IDF ranking."""

import math
from collections import defaultdict
from typing import Dict, Iterator, List, Tuple

from seekwell.analysis import analyze


class PostingList(dict):
    """Postings of one term: document id -> term frequency.

    `lookups` counts how many queries have walked this list; the index reports
    the busiest terms from it so they can be kept warm in a cache.
    """

    def __init__(self) -> None:
        super().__init__()
        self.lookups = 0

    @property
    def doc_freq(self) -> int:
        """Number of documents that contain the term."""
        return len(self)


class InvertedIndex:
    """Maps analyzed terms to their postings and ranks documents for free-text queries."""

    def __init__(self) -> None:
        self._postings: Dict[str, PostingList] = {}
        self._lengths: Dict[int, int] = {}  # doc id -> number of indexed terms

    def __len__(self) -> int:
        return len(self._lengths)

    def add(self, doc_id: int, text: str) -> None:
        """Index a document under a new id; ids must be unique."""
        if doc_id in self._lengths:
            raise ValueError(f"document {doc_id} is already indexed")
        terms = list(analyze(text))
        self._lengths[doc_id] = len(terms)
        for term in terms:
            postings = self._postings.setdefault(term, PostingList())
            postings[doc_id] = postings.get(doc_id, 0) + 1

    def vocabulary(self) -> List[str]:
        """All indexed terms in alphabetical order."""
        return sorted(self._postings)

    def iter_postings(self, query: str) -> Iterator[Tuple[int, str, int]]:
        """
        Lazily walks the postings of a free-text query, term at a time, yielding one (doc_id, term, term_frequency) triple per posting. The query is analyzed exactly like the documents were when they were added, so stopwords disappear and accented or inflected forms meet their indexed form. Each distinct term is walked once, in the order it first appears in the query, and its postings come out by ascending document id; terms missing from the index yield nothing. Walking a term counts as one lookup in the per-term statistics that back the index's hot-term report. The lookup is counted when the term's first posting is about to be yielded, so creating the iterator counts nothing, a partially consumed iterator only counts the terms it reached, and missing terms are never counted.

        Input-Output Arguments
        :param self: InvertedIndex. The index holding the postings of every term.
        :param query: str. Free text typed by the user; may contain capitals, accents, punctuation, stopwords and repeated words.
        :return: Iterator[Tuple[int, str, int]]. (document id, analyzed term, frequency of the term in that document) triples.
        """
        walked = set()
        for term in analyze(query):
            if term in walked:
                continue
            walked.add(term)
            postings = self._postings.get(term)
            if postings is None:
                continue
            postings.lookups += 1
            for doc_id in sorted(postings):
                yield doc_id, term, postings[doc_id]

    def idf(self, term: str) -> float:
        """Smoothed inverse document frequency of an analyzed term (0.0 if it is not indexed)."""
        postings = self._postings.get(term)
        if not postings:
            return 0.0
        return math.log(1 + len(self._lengths) / postings.doc_freq)

    def rank(self, query: str, k: int = 10) -> List[Tuple[int, float]]:
        """Top-k documents by length-normalized TF-IDF, best first, ties by document id."""
        scores: Dict[int, float] = defaultdict(float)
        for doc_id, term, tf in self.iter_postings(query):
            scores[doc_id] += tf / self._lengths[doc_id] * self.idf(term)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    def hot_terms(self, n: int = 5) -> List[Tuple[str, int]]:
        """The n most looked-up terms with their lookup counts, busiest first, ties alphabetical."""
        counted = [(term, postings.lookups) for term, postings in self._postings.items() if postings.lookups]
        counted.sort(key=lambda item: (-item[1], item[0]))
        return counted[:n]
