"""Ranked conjunctive retrieval over an InvertedIndex with log-tf and smoothed-idf weights."""

import math
from functools import lru_cache, reduce
from typing import Dict, List, NamedTuple

from beacon.analysis import analyze
from beacon.index import InvertedIndex


class Hit(NamedTuple):
    """One ranked search result."""

    doc_id: str
    score: float


@lru_cache(maxsize=4096)
def idf(doc_freq: int, doc_count: int) -> float:
    """Smoothed inverse document frequency ln(1 + N / df); always positive. Cached, as it only
    depends on two integers that repeat across queries."""
    return math.log(1.0 + doc_count / doc_freq)


def tf_weight(term_freq: int) -> float:
    """Sub-linear term-frequency weight: 1 + log2(tf) for a positive tf, else 0."""
    return 1.0 + math.log2(term_freq) if term_freq > 0 else 0.0


def retrieve(index: InvertedIndex, query: str, k: int = 5) -> List[Hit]:
    """
    Returns the k best documents for a free-text query. The query goes through the same text analysis as the indexed documents, and a term repeated in the query counts once. Only documents that contain every query term are hits, so a query with no usable term, or with a term that no document contains, returns an empty list. The score of a hit is the sum, over the query terms, of the project's term-frequency weight for the term in that document multiplied by the project's inverse document frequency of the term in the index. Hits are ordered by score, highest first, and ties are broken by document id in ascending order. A k below 1 raises ValueError.

    Input-Output Arguments
    :param index: InvertedIndex. The index to search.
    :param query: str. The raw query text typed by the user.
    :param k: int, optional. The maximum number of hits to return. Defaults to 5.
    :return: List[Hit]. The best hits, each holding a document id and its score, best first.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    terms = list(dict.fromkeys(analyze(query)))
    if not terms:
        return []
    lists = [index.postings(term) for term in terms]
    matching = reduce(lambda docs, plist: docs & plist.keys(), lists[1:], set(lists[0]))
    total = index.doc_count
    hits = [Hit(doc_id, sum(tf_weight(plist[doc_id]) * idf(len(plist), total) for plist in lists))
            for doc_id in matching]
    hits.sort(key=lambda hit: (-hit.score, hit.doc_id))
    return hits[:k]


def explain(index: InvertedIndex, query: str, doc_id: str) -> Dict[str, float]:
    """Per-term contribution to a document's score, for debugging rankings."""
    total = index.doc_count
    parts: Dict[str, float] = {}
    for term in dict.fromkeys(analyze(query)):
        plist = index.postings(term)
        if doc_id in plist:
            parts[term] = tf_weight(plist[doc_id]) * idf(len(plist), total)
    return parts
