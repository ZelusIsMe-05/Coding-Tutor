"""Combining the rankings of several retrievers into one result list."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Dict, List, Mapping, Sequence, Tuple

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    """Lower-case the text and split it into alphanumeric words."""
    return _WORD.findall(text.lower())


class FusionError(Exception):
    """Base class for errors raised while fusing rankings."""


class DuplicateHit(FusionError):
    """Raised when one retriever lists the same document twice in a single ranking.
    Built from the repeated document id, available as `doc_id`."""

    def __init__(self, doc_id: str) -> None:
        super().__init__(f"document {doc_id!r} appears twice in one ranking")
        self.doc_id = doc_id


class Retriever(ABC):
    """A ranked-retrieval backend. `name` labels it in reports and `weight`
    (non-negative, default 1.0) scales its votes when rankings are fused."""

    name = "retriever"

    def __init__(self, weight: float = 1.0) -> None:
        if weight < 0:
            raise ValueError("weight must be non-negative")
        self.weight = weight

    @abstractmethod
    def ranking(self, query: str, depth: int) -> List[str]:
        """Return at most depth document ids for the query, best first."""


class KeywordRetriever(Retriever):
    """Ranks documents by how many distinct query words they contain, ties by document id."""

    name = "keyword"

    def __init__(self, docs: Mapping[str, str], weight: float = 1.0) -> None:
        super().__init__(weight)
        self._words = {doc_id: set(_tokens(text)) for doc_id, text in docs.items()}

    def ranking(self, query: str, depth: int) -> List[str]:
        wanted = set(_tokens(query))
        scored = sorted((-len(wanted & words), doc_id) for doc_id, words in self._words.items())
        return [doc_id for negative, doc_id in scored if negative < 0][:depth]


class RecencyRetriever(Retriever):
    """Ranks the documents that mention any query word by year, newest first."""

    name = "recency"

    def __init__(self, docs: Mapping[str, Tuple[int, str]], weight: float = 1.0) -> None:
        super().__init__(weight)
        self._docs = {doc_id: (year, set(_tokens(text))) for doc_id, (year, text) in docs.items()}

    def ranking(self, query: str, depth: int) -> List[str]:
        wanted = set(_tokens(query))
        hits = [(-year, doc_id) for doc_id, (year, words) in self._docs.items() if wanted & words]
        return [doc_id for _, doc_id in sorted(hits)][:depth]


def fuse_rankings(
    query: str,
    retrievers: Sequence[Retriever],
    limit: int = 10,
    depth: int = 50,
    k: int = 60,
) -> List[Tuple[str, float]]:
    """
    Merges the rankings of several retrievers into one result list with weighted reciprocal-rank fusion. Every retriever is asked for at most depth documents for the query. A document at 1-based position r of a retriever's ranking receives that retriever's weight divided by (k + r), and its fused score is the sum of the votes it gets from all retrievers. Retrievers whose weight is zero are muted and are not queried at all. A document found by several retrievers is normal, but a retriever that lists the same document twice in one ranking is faulty, and the dedicated exception the module defines for that case is raised. Results are ordered by fused score, highest first, with ties broken by document id, and cut to limit entries.

    Input-Output Arguments
    :param query: str. The user query, passed unchanged to every retriever.
    :param retrievers: Sequence[Retriever]. The retrievers whose rankings are fused.
    :param limit: int, optional. Maximum number of results; must be at least 1, otherwise ValueError is raised. Defaults to 10.
    :param depth: int, optional. How many documents each retriever is asked for. Defaults to 50.
    :param k: int, optional. Rank offset of the fusion formula. Defaults to 60.
    :return: List[Tuple[str, float]]. (document id, fused score) pairs, best first.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    scores: Dict[str, float] = defaultdict(float)
    for retriever in retrievers:
        if retriever.weight <= 0:
            continue
        seen = set()
        for rank, doc_id in enumerate(retriever.ranking(query, depth), start=1):
            if doc_id in seen:
                raise DuplicateHit(doc_id)
            seen.add(doc_id)
            scores[doc_id] += retriever.weight / (k + rank)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ordered[:limit]


def explain(
    doc_id: str,
    query: str,
    retrievers: Sequence[Retriever],
    depth: int = 50,
    k: int = 60,
) -> Dict[str, float]:
    """Return each unmuted retriever's vote for one document, keyed by retriever name."""
    votes: Dict[str, float] = {}
    for retriever in retrievers:
        if retriever.weight <= 0:
            continue
        ranked = retriever.ranking(query, depth)
        if doc_id in ranked:
            votes[retriever.name] = retriever.weight / (k + ranked.index(doc_id) + 1)
    return votes


def overlap_at(retrievers: Sequence[Retriever], query: str, depth: int) -> float:
    """Jaccard overlap of the top-depth document sets of all retrievers (1.0 when fewer than two)."""
    sets = [set(r.ranking(query, depth)) for r in retrievers]
    if len(sets) < 2:
        return 1.0
    union = set().union(*sets)
    return len(set.intersection(*sets)) / len(union) if union else 1.0
