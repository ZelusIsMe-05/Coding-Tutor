"""Recency-aware re-ranking of search hits."""

from enum import Enum
from typing import Dict, List, Mapping, Sequence, Tuple

from sifter.clock import ticks_to_hours


class Decay(Enum):
    """Recency profiles; each value is a half-life in hours, 0 meaning no decay."""

    NONE = 0
    ARCHIVE = 24 * 365
    WEEKLY = 24 * 7
    NEWS = 36
    LIVE = 3

    def factor(self, age_hours: float) -> float:
        """Weight in (0, 1] for a document of the given age, halved once per half-life.

        NONE always gives 1.0, and so does a document dated in the future.
        """
        if self is Decay.NONE or age_hours <= 0:
            return 1.0
        return 0.5 ** (age_hours / self.value)

    @classmethod
    def parse(cls, name: str) -> "Decay":
        """Look a profile up by its case-insensitive name, as written in config files."""
        try:
            return cls[name.strip().upper()]
        except KeyError:
            raise ValueError(f"unknown decay profile: {name!r}") from None


def rerank_by_age(hits: Sequence[Tuple[str, float]], published: Mapping[str, int], now: int,
                  decay: Decay = Decay.NEWS) -> List[Tuple[str, float]]:
    """
    Re-scores search hits by the age of their documents and returns them in the new order. Each hit's score is multiplied by the decay profile's weight for the document's age at `now`, so older documents lose more of their score. A hit whose document has no known publication time keeps its score. The result is sorted by the new score, highest first, and hits with equal new scores keep their input order. The input sequence is not modified.

    Input-Output Arguments
    :param hits: Sequence[Tuple[str, float]]. (document id, score) pairs, for example from a BM25 search.
    :param published: Mapping[str, int]. The publication time of each document, as stored by the indexer.
    :param now: int. The current time, in the same format as the publication times.
    :param decay: Decay, optional. The recency profile to apply. Defaults to Decay.NEWS.
    :return: List[Tuple[str, float]]. The re-scored (document id, score) pairs, best first.
    """
    rescored = []
    for doc_id, score in hits:
        stamp = published.get(doc_id)
        if stamp is not None:
            score *= decay.factor(ticks_to_hours(now - stamp))
        rescored.append((doc_id, score))
    rescored.sort(key=lambda hit: -hit[1])
    return rescored


def ages_in_hours(published: Mapping[str, int], now: int) -> Dict[str, float]:
    """Age of every document at `now`, in hours."""
    return {doc_id: ticks_to_hours(now - stamp) for doc_id, stamp in published.items()}


def newest(published: Mapping[str, int], k: int = 10) -> List[str]:
    """The k most recently published document ids, newest first, ties by id."""
    return sorted(published, key=lambda doc_id: (-published[doc_id], doc_id))[:k]
