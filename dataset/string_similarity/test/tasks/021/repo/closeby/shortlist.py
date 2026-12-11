"""Bounded, always-sorted shortlists of fuzzy matches for one query."""

from bisect import bisect_right
from typing import Iterable, Iterator, List, Optional, Tuple

from closeby.jaro import jaro_winkler
from closeby.ordering import shortlist_key


class Shortlist:
    """Keeps the candidates most similar to one query, best first, up to a capacity."""

    def __init__(self, query: str, capacity: int = 5) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._query = query.casefold()
        self._capacity = capacity
        self._entries: List[Tuple[str, float]] = []

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[str]:
        return (candidate for candidate, _ in self._entries)

    def offer_all(self, candidates: Iterable[str]) -> int:
        """Offer every candidate in turn; return how many were accepted when offered."""
        return sum(1 for candidate in candidates if self.offer(candidate))

    def offer(self, candidate: str) -> bool:
        """
        Considers one candidate for the shortlist. The candidate is scored against the shortlist's query, ignoring case, and is kept if it ranks among the best candidates seen so far. The shortlist stays ordered best first using the project's usual ordering for fuzzy matches, which also decides between candidates with equal or nearly equal scores. It never holds more entries than its capacity: when a newcomer would make it too long, the worst entry is dropped, and a candidate that would rank below a full shortlist is not added. A candidate that is already on the shortlist, ignoring case, is not added again. Kept candidates keep their original spelling.

        Input-Output Arguments
        :param self: Shortlist. The shortlist that holds the query, the ranked entries and the capacity.
        :param candidate: str. The string to consider.
        :return: bool. True if the candidate was added to the shortlist, False otherwise.
        """
        folded = candidate.casefold()
        if any(word.casefold() == folded for word, _ in self._entries):
            return False
        score = jaro_winkler(self._query, folded)
        position = bisect_right(self._entries, shortlist_key(candidate, score),
                                key=lambda entry: shortlist_key(*entry))
        if position >= self._capacity:
            return False
        self._entries.insert(position, (candidate, score))
        del self._entries[self._capacity:]
        return True

    def best(self) -> Optional[str]:
        """The top-ranked candidate, or None while the shortlist is empty."""
        return self._entries[0][0] if self._entries else None

    def scored(self) -> List[Tuple[str, float]]:
        """The entries as (candidate, similarity) pairs, best first, scores rounded to 4 places."""
        return [(candidate, round(score, 4)) for candidate, score in self._entries]
