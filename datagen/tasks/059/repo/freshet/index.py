"""Inverted index whose postings remember when each document was published."""

from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

from freshet.analysis import fold, terms


class ClockSkewError(RuntimeError):
    """The caller's clock is behind the index: a relevant document is dated in its future."""


class RecencyIndex:
    """Maps terms to the documents that contain them and keeps publication times."""

    def __init__(self) -> None:
        self._postings: Dict[str, Set[str]] = defaultdict(set)
        self._published: Dict[str, datetime] = {}

    def add(self, doc_id: str, text: str, published: datetime) -> None:
        """Index a document under every folded term of its text."""
        if doc_id in self._published:
            raise ValueError(f"document {doc_id!r} is already indexed")
        self._published[doc_id] = published
        for term in terms(text):
            self._postings[term].add(doc_id)

    def __len__(self) -> int:
        return len(self._published)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._published

    def _dated_postings(self, term: str) -> List[Tuple[str, datetime]]:
        """(doc_id, published) pairs of the documents containing a term, which is folded
        like indexed text; sorted by id, empty for an unknown term."""
        doc_ids = self._postings.get(fold(term), set())
        return [(doc_id, self._published[doc_id]) for doc_id in sorted(doc_ids)]

    def span(self) -> Optional[timedelta]:
        """Time between the oldest and the newest document, None for an empty index."""
        if not self._published:
            return None
        return max(self._published.values()) - min(self._published.values())

    def fresh_matches(self, term: str, now: datetime,
                      window: timedelta = timedelta(days=7)) -> List[str]:
        """
        Returns the ids of the documents that contain the term and were published within the window that ends at now, newest first; documents published at the same moment are ordered by id. A document published exactly one window before now still counts, and so does one published exactly at now. The term is matched the same way as indexed text, and an unknown term gives an empty list. If any document containing the term is dated after now, the caller's clock is behind the index and the index's clock-skew error is raised, even when other documents match; documents that do not contain the term are never checked. A window that is zero or negative raises ValueError.

        Input-Output Arguments
        :param self: RecencyIndex. The index holding the documents, their terms and their publication times.
        :param term: str. A single query term, in any case and with or without accents.
        :param now: datetime. The caller's current time, the end of the window.
        :param window: timedelta, optional. How far back from now a document may have been published. Defaults to seven days.
        :return: List[str]. The matching document ids, newest first.
        """
        if window <= timedelta(0):
            raise ValueError("window must be positive")
        oldest = now - window
        hits = []
        for doc_id, published in self._dated_postings(term):
            if published > now:
                raise ClockSkewError(
                    f"{doc_id!r} is dated {published.isoformat()}, after {now.isoformat()}")
            if published >= oldest:
                hits.append((now - published, doc_id))
        hits.sort()
        return [doc_id for _, doc_id in hits]

    def published_on(self, day: date) -> List[str]:
        """Ids of the documents published on a calendar day, in time order."""
        start = datetime(day.year, day.month, day.day)
        end = start + timedelta(days=1)
        same_day = [(when, doc_id) for doc_id, when in self._published.items() if start <= when < end]
        return [doc_id for _, doc_id in sorted(same_day)]

    def forget_before(self, cutoff: datetime) -> int:
        """Drop every document published before cutoff and return how many were dropped."""
        stale = {doc_id for doc_id, when in self._published.items() if when < cutoff}
        for doc_id in stale:
            del self._published[doc_id]
        for term in list(self._postings):
            self._postings[term] -= stale
            if not self._postings[term]:
                del self._postings[term]
        return len(stale)
