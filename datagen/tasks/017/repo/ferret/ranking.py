"""Ranked retrieval over an impact-ordered index with sublinear TF-IDF weights."""

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ferret.postings import ImpactIndex
from ferret.textproc import analyze

# A search result: (doc_id, score).
Hit = Tuple[int, float]


def tfidf_weight(tf: int, df: int, n_docs: int) -> float:
    """Sublinear TF-IDF weight of a term in one document:
    (1 + ln tf) * (ln((1 + n_docs) / (1 + df)) + 1). The smoothed idf stays positive
    even for a term that occurs in every document."""
    if tf <= 0:
        return 0.0
    return (1.0 + math.log(tf)) * (math.log((1.0 + n_docs) / (1.0 + df)) + 1.0)


class Ranker:
    """Scores the documents of an ImpactIndex against free-text queries."""

    def __init__(self, index: ImpactIndex) -> None:
        self._index = index

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "Ranker":
        """Build a ranker over raw texts; document ids follow the order of the texts."""
        index = ImpactIndex()
        for text in texts:
            index.add(analyze(text))
        return cls(index)

    @property
    def document_count(self) -> int:
        """Number of documents the ranker can return."""
        return len(self._index)

    def rank(self, query: str, limit: int = 5) -> List[Hit]:
        """
        Ranks the indexed documents against a free-text query. The query is analyzed exactly like the documents were at indexing time, and each distinct query term then adds, for every document that contains it, the project's TF-IDF weight computed from the term's frequency in that document, the number of documents that contain the term and the number of indexed documents. Documents that match no query term are left out. The result is ordered by descending score, ties going to the smaller document id, and holds at most `limit` hits; it is empty when no query term occurs in the index. A `limit` smaller than 1 raises ValueError.

        Input-Output Arguments
        :param self: Ranker. An instance of the Ranker class that wraps the index to search.
        :param query: str. The raw query text typed by the user.
        :param limit: int, optional. Maximum number of hits to return. Defaults to 5.
        :return: List[Tuple[int, float]]. (doc_id, score) pairs, best first.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        n_docs = len(self._index)
        scores: Dict[int, float] = {}
        # dict.fromkeys keeps the first occurrence of each term, in query order.
        for term in dict.fromkeys(analyze(query)):
            postings = self._index.postings(term)
            df = len(postings)
            for tf, doc_id in postings:
                scores[doc_id] = scores.get(doc_id, 0.0) + tfidf_weight(tf, df, n_docs)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:limit]

    def best_document(self, query: str) -> Optional[int]:
        """Id of the single best document for a query, or None when nothing matches."""
        hits = self.rank(query, limit=1)
        return hits[0][0] if hits else None

    @staticmethod
    def format_hits(hits: Sequence[Hit], titles: Sequence[str]) -> List[str]:
        """Render hits as 'title (score)' lines, scores rounded to three decimals."""
        return [f"{titles[doc_id]} ({score:.3f})" for doc_id, score in hits]


def fuse_rankings(runs: Sequence[Sequence[Hit]], k: int = 60) -> List[Hit]:
    """Reciprocal rank fusion of several result lists: each document earns 1 / (k + rank)
    per list it appears in (rank starting at 1). Best fused score first, ties by doc id."""
    fused: Dict[int, float] = {}
    for run in runs:
        for position, (doc_id, _score) in enumerate(run, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + position)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
