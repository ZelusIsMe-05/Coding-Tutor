"""A small BM25 index that rotates equally relevant results between requests."""

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Mapping, Optional, Tuple

_WORD = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset({"a", "an", "and", "in", "is", "of", "on", "the", "to", "with"})


def analyze(text: str) -> List[str]:
    """Lower-case text, split it into alphanumeric runs and drop stop words."""
    return [token for token in _WORD.findall(text.lower()) if token not in STOP_WORDS]


class BM25Index:
    """Inverted index over short documents, scored with Okapi BM25."""

    def __init__(self, k1: float = 1.2, b: float = 0.75,
                 exposure: Optional[Mapping[str, int]] = None) -> None:
        self.k1 = k1
        self.b = b
        self._postings: Dict[str, Counter] = defaultdict(Counter)
        self._lengths: Dict[str, int] = {}
        self._texts: Dict[str, str] = {}
        # doc id -> number of times the document was shown to a user,
        # optionally carried over from an earlier session
        self.exposure: Counter = Counter(exposure or {})

    def add(self, doc_id: str, text: str) -> None:
        """Index a document; adding the same id twice is an error."""
        if doc_id in self._lengths:
            raise ValueError(f"document {doc_id!r} is already indexed")
        terms = analyze(text)
        self._lengths[doc_id] = len(terms)
        self._texts[doc_id] = text
        for term, tf in Counter(terms).items():
            self._postings[term][doc_id] = tf

    def __len__(self) -> int:
        return len(self._lengths)

    def text(self, doc_id: str) -> str:
        """Return the raw text of an indexed document."""
        return self._texts[doc_id]

    def idf(self, term: str) -> float:
        """BM25 idf with the +1 smoothing that keeps it positive."""
        df = len(self._postings.get(term, ()))
        n = len(self._lengths)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def rank(self, query: str) -> List[Tuple[str, float]]:
        """Analyze the query and BM25-score every document containing a query term.

        Returns (doc_id, score) pairs, best first, equal scores by doc id; empty if nothing matches.
        """
        terms = analyze(query)
        if not terms or not self._lengths:
            return []
        avg_len = sum(self._lengths.values()) / len(self._lengths)
        scores: Counter = Counter()
        for term in terms:
            idf = self.idf(term)
            for doc_id, tf in self._postings.get(term, {}).items():
                norm = self.k1 * (1 - self.b + self.b * self._lengths[doc_id] / avg_len)
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))

    def most_exposed(self, n: int = 3) -> List[Tuple[str, int]]:
        """Exposure report: the n documents shown most often, with their counts."""
        return self.exposure.most_common(n)


def serve(index: BM25Index, query: str, k: int = 3) -> List[str]:
    """
    Returns the ids of the k most relevant documents for a query, as one page of results shown to a user, and remembers that they were shown. Relevance is the index's usual BM25 ranking of the query. Among documents with exactly the same score, those shown fewer times so far come first, counting exposure the index already carried over from earlier sessions, and remaining ties go by document id; repeating an identical query therefore rotates equally relevant documents. Every returned document counts as shown once more, which the index's exposure report reflects. A query that matches nothing returns an empty list and records nothing. A k below 1 raises ValueError.

    Input-Output Arguments
    :param index: BM25Index. The index to search; its exposure history is read and updated.
    :param query: str. The query as typed by the user.
    :param k: int, optional. Page size, the maximum number of ids to return. Defaults to 3.
    :return: List[str]. Ids of the documents shown, in display order.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    ranked = index.rank(query)
    ranked.sort(key=lambda pair: (-pair[1], index.exposure[pair[0]], pair[0]))
    page = [doc_id for doc_id, _score in ranked[:k]]
    for doc_id in page:
        index.exposure[doc_id] += 1
    return page


def snippet(index: BM25Index, doc_id: str, query: str, width: int = 30) -> str:
    """Return about `width` characters of a document around its first query term."""
    text = index.text(doc_id)
    terms = set(analyze(query))
    for match in _WORD.finditer(text.lower()):
        if match.group() in terms:
            start = max(0, match.start() - width // 2)
            prefix = "..." if start > 0 else ""
            suffix = "..." if start + width < len(text) else ""
            return prefix + text[start:start + width].strip() + suffix
    return text[:width].strip()
