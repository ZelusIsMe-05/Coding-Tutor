"""Query front end: turns free-text queries into ranked, pageable hits."""

import math
from typing import Dict, Iterable, List, NamedTuple

from trawler.analysis import analyze
from trawler.index import InvertedIndex
from trawler.results import Hit
from trawler.settings import RELATIVE_CUTOFF


class Page(NamedTuple):
    """A slice of ranked hits plus what a result page needs to draw its pager."""

    hits: List[Hit]
    number: int
    total_pages: int

    @property
    def has_next(self) -> bool:
        return self.number < self.total_pages

    @property
    def has_previous(self) -> bool:
        return self.number > 1


def describe(hit: Hit) -> str:
    """One-line human-readable summary of a hit, used by the command-line client."""
    terms = ", ".join(hit.terms) if hit.terms else "-"
    return f"{hit.doc_id:<12} {hit.score:7.3f}  [{terms}]"


def is_blank_query(query: str) -> bool:
    """True when the raw query has no alphanumeric character at all."""
    return not any(ch.isalnum() for ch in query)


def gather_hits(index: InvertedIndex, query: str, limit: int = 10) -> List[Hit]:
    """
    Runs a free-text query against an index and returns the best-matching documents. The query goes through the same analysis as indexed text, and a term that appears several times in the query counts only once. A document's score is the sum of the BM25 contributions of the distinct query terms it contains. Documents whose score is below the project's relative cutoff, a fixed fraction of the best document's score, are discarded as noise. The remaining hits are ordered by score, highest first, with ties broken by ascending document id, and each hit lists the query terms it matched in query order. A query with no usable terms, or one that matches no document, gives an empty list.

    Input-Output Arguments
    :param index: InvertedIndex. The index to search.
    :param query: str. Free text typed by the user.
    :param limit: int, optional. Maximum number of hits to return; must be at least 1, otherwise a ValueError is raised. Defaults to 10.
    :return: List[Hit]. The ranked hits, best first.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    terms = list(dict.fromkeys(analyze(query)))
    totals: Dict[str, float] = {}
    matched: Dict[str, List[str]] = {}
    for term in terms:
        for doc_id, weight in index.bm25_scores(term).items():
            totals[doc_id] = totals.get(doc_id, 0.0) + weight
            matched.setdefault(doc_id, []).append(term)
    if not totals:
        return []
    floor = max(totals.values()) * RELATIVE_CUTOFF
    kept = [doc_id for doc_id, score in totals.items() if score >= floor]
    kept.sort(key=lambda doc_id: (-totals[doc_id], doc_id))
    return [Hit(doc_id, totals[doc_id], tuple(matched[doc_id])) for doc_id in kept[:limit]]


def paginate(hits: List[Hit], page: int = 1, per_page: int = 10) -> Page:
    """Cut a ranked hit list into pages and return the requested one (1-based)."""
    if per_page < 1:
        raise ValueError("per_page must be at least 1")
    total_pages = max(1, math.ceil(len(hits) / per_page))
    page = min(max(page, 1), total_pages)
    start = (page - 1) * per_page
    return Page(hits[start:start + per_page], page, total_pages)


def fuse(result_lists: Iterable[List[Hit]]) -> List[Hit]:
    """Merge hit lists from several shards, keeping each document's best-scoring hit."""
    best: Dict[str, Hit] = {}
    for hits in result_lists:
        for hit in hits:
            current = best.get(hit.doc_id)
            if current is None or hit.score > current.score:
                best[hit.doc_id] = hit
    return sorted(best.values(), key=lambda hit: (-hit.score, hit.doc_id))


def render(hits: List[Hit]) -> str:
    """Render hits as a numbered text listing, one line per hit."""
    if not hits:
        return "no results"
    return "\n".join(f"{rank:>3}. {describe(hit)}" for rank, hit in enumerate(hits, 1))
