"""A time-aware inverted index for dated documents such as news items or posts."""

from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

from archivo.text import terms_of

# One posting per (term, document): (published, doc_id, term_frequency).
Posting = Tuple[datetime, str, int]


class DatedIndex:
    """Inverted index whose posting lists are kept sorted by publication time."""

    class UnknownTerm(LookupError):
        """Raised when a query names a term that has no postings in the index."""

    def __init__(self) -> None:
        self._postings: Dict[str, List[Posting]] = {}
        self._published: Dict[str, datetime] = {}

    def __len__(self) -> int:
        return len(self._published)

    def __contains__(self, term: str) -> bool:
        return term in self._postings

    def add(self, doc_id: str, text: str, published: datetime) -> None:
        """Index a document under its publication time; document ids must be unique."""
        if doc_id in self._published:
            raise ValueError(f"document {doc_id!r} is already indexed")
        self._published[doc_id] = published
        for term, tf in Counter(terms_of(text)).items():
            postings = self._postings.setdefault(term, [])
            postings.append((published, doc_id, tf))
            postings.sort()

    def published_at(self, doc_id: str) -> datetime:
        """Return when an indexed document was published."""
        return self._published[doc_id]

    def coverage(self) -> Tuple[datetime, datetime]:
        """Return the earliest and the latest publication time in the index."""
        if not self._published:
            raise ValueError("the index is empty")
        return min(self._published.values()), max(self._published.values())

    def documents_between(self, start: datetime, end: datetime) -> List[str]:
        """Return the ids of documents published in [start, end), oldest first."""
        hits = sorted((when, doc_id) for doc_id, when in self._published.items() if start <= when < end)
        return [doc_id for _, doc_id in hits]

    def term_timeline(self, term: str, end: datetime, bucket: timedelta, buckets: int = 7) -> List[int]:
        """
        Counts how often a term occurred over a run of consecutive, equally long time buckets that finish at `end`. The window is made of the `buckets` buckets just before `end`. Each bucket includes its starting instant and excludes its ending instant, so a document published exactly at `end` falls outside the window, and a document published exactly on the boundary between two buckets belongs to the later one. Every document published inside the window adds the number of times it contains the term to its bucket. Buckets are listed oldest first. A bucket length that is not positive, or fewer than one bucket, raises ValueError. If the term has no postings in the index at all (it was never indexed, or all of its documents have been pruned), the index's dedicated unknown-term error is raised; a known term that simply does not occur inside the window gives a list of zeros.

        Input-Output Arguments
        :param self: DatedIndex. The index that holds the postings of every term together with publication times.
        :param term: str. The term to chart, in the lower-case form the index stores.
        :param end: datetime. The exclusive end of the window.
        :param bucket: timedelta. The length of every bucket.
        :param buckets: int, optional. How many buckets to return. Defaults to 7.
        :return: List[int]. The number of occurrences of the term in each bucket, oldest bucket first.
        """
        if bucket <= timedelta(0) or buckets < 1:
            raise ValueError("bucket must be a positive duration and buckets at least 1")
        postings = self._postings.get(term)
        if postings is None:
            raise self.UnknownTerm(term)
        start = end - bucket * buckets
        counts = [0] * buckets
        for published, _doc_id, tf in postings:
            if start <= published < end:
                counts[(published - start) // bucket] += tf
        return counts

    def latest(self, term: str, n: int = 5) -> List[str]:
        """Return up to n ids of the newest documents containing the term, newest first."""
        if n <= 0:
            return []
        postings = self._postings.get(term, [])
        return [doc_id for _, doc_id, _ in reversed(postings[-n:])]

    def fresh_documents(self, now: datetime, max_age: timedelta) -> List[str]:
        """Return the ids of documents published at most max_age before now, newest first."""
        cutoff = now - max_age
        hits = sorted(
            ((when, doc_id) for doc_id, when in self._published.items() if cutoff <= when <= now),
            reverse=True,
        )
        return [doc_id for _, doc_id in hits]

    def prune_before(self, cutoff: datetime) -> int:
        """Forget every document published before cutoff and return how many were removed.

        Terms left without postings are removed from the index as well.
        """
        expired = {doc_id for doc_id, when in self._published.items() if when < cutoff}
        for doc_id in expired:
            del self._published[doc_id]
        for term in list(self._postings):
            kept = [posting for posting in self._postings[term] if posting[1] not in expired]
            if kept:
                self._postings[term] = kept
            else:
                del self._postings[term]
        return len(expired)
