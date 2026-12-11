"""A time-windowed log of search queries with fuzzy recall."""

from collections import Counter
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from doppel.distance import transposition_distance

DEFAULT_WINDOW = timedelta(days=30)


def recall_order(distance: int, age: timedelta, text: str) -> Tuple[int, int, int, str]:
    """Sort key for recalled queries.

    Closer queries first; among equally close ones, fewer whole days old first (queries
    from the last 24 hours count as equally fresh), then longer text, then alphabetical.
    """
    return (distance, age.days, -len(text), text)


class QueryLog:
    """Remembers queries with their timestamps; entries older than the window are ignored."""

    def __init__(self, window: timedelta = DEFAULT_WINDOW) -> None:
        if window <= timedelta(0):
            raise ValueError("window must be positive")
        self._window = window
        # (timestamp, text) pairs in the order they were recorded
        self._entries: List[Tuple[datetime, str]] = []

    def record(self, text: str, at: datetime) -> None:
        """Store a query issued at the given moment; inner whitespace is collapsed, blank queries are ignored."""
        text = " ".join(text.split())
        if text:
            self._entries.append((at, text))

    def __len__(self) -> int:
        return len(self._entries)

    def expire(self, now: datetime) -> int:
        """Forget the entries older than the window; return how many were dropped."""
        cutoff = now - self._window
        kept = [(at, text) for at, text in self._entries if at >= cutoff]
        dropped = len(self._entries) - len(kept)
        self._entries = kept
        return dropped

    def last_seen(self, text: str) -> Optional[datetime]:
        """Most recent moment the exact query was recorded, or None if it never was."""
        stamps = [at for at, seen in self._entries if seen == text]
        return max(stamps) if stamps else None

    def recall(self, query: str, now: datetime, max_distance: int = 2) -> List[str]:
        """
        Finds earlier queries that resemble the given one. Only queries recorded within the log's retention window before now are considered; a query exactly as old as the window still counts, and entries stamped after now are ignored. A query recorded several times is returned once and is aged from its most recent use. Resemblance is measured with the project's edit distance for queries, and only queries at most max_distance edits away are returned. The results are ordered by the project's ranking rule for recalled queries, closest first. Raises ValueError if max_distance is negative.

        Input-Output Arguments
        :param self: QueryLog. The log holding the recorded queries and its retention window.
        :param query: str. The query being typed.
        :param now: datetime. The current moment; ages are measured from it.
        :param max_distance: int, optional. The largest edit distance a recalled query may have. Defaults to 2.
        :return: List[str]. The distinct recalled queries, best first. Empty if none is close enough.
        """
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative")
        cutoff = now - self._window
        latest: Dict[str, datetime] = {}
        for at, text in self._entries:
            if cutoff <= at <= now and (text not in latest or at > latest[text]):
                latest[text] = at
        ranked = []
        for text, at in latest.items():
            distance = transposition_distance(query, text)
            if distance <= max_distance:
                ranked.append((recall_order(distance, now - at, text), text))
        ranked.sort()
        return [text for _, text in ranked]

    def daily_counts(self, now: datetime) -> Dict[date, int]:
        """Number of queries recorded on each calendar day inside the window, oldest day first."""
        cutoff = now - self._window
        counts = Counter(at.date() for at, _ in self._entries if cutoff <= at <= now)
        return dict(sorted(counts.items()))

    def top_queries(self, now: datetime, n: int = 5) -> List[Tuple[str, int]]:
        """The n most often recorded queries inside the window, ties in alphabetical order."""
        cutoff = now - self._window
        counts = Counter(text for at, text in self._entries if cutoff <= at <= now)
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]
