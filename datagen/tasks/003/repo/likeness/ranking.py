"""Rank candidate strings by their similarity to a query."""

from functools import total_ordering
from typing import Iterable, List, Optional, Tuple

from likeness.metrics import resolve_metric


@total_ordering
class Match:
    """A candidate and its similarity score; sorting puts the best match first.

    Higher scores come first; among equal scores the shorter candidate comes
    first, then alphabetical order decides.
    """

    __slots__ = ("text", "score")

    def __init__(self, text: str, score: float) -> None:
        self.text = text
        self.score = score

    def _key(self) -> Tuple[float, int, str]:
        return (-self.score, len(self.text), self.text)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Match):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: "Match") -> bool:
        if not isinstance(other, Match):
            return NotImplemented
        return self._key() < other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        return f"Match({self.text!r}, {self.score:.3f})"


def rank_candidates(query: str, candidates: Iterable[str], metric: str = "lev",
                    cutoff: float = 0.0, limit: Optional[int] = None) -> List[Match]:
    """
    Ranks candidate strings by how similar they are to the query under the named similarity measure. The measure is looked up among those registered in the project, so any registered name or alias is accepted, and an unknown name is reported the same way the registry reports it. Each distinct candidate is scored once, candidates scoring below the cutoff are dropped, and the rest are returned best first in the natural order of Match objects. The cutoff must lie between 0 and 1 inclusive, otherwise ValueError is raised. No candidates give an empty list.

    Input-Output Arguments
    :param query: str. The string to look up.
    :param candidates: Iterable[str]. The strings to compare with the query; duplicates are allowed.
    :param metric: str, optional. Name or alias of a registered similarity measure. Defaults to "lev".
    :param cutoff: float, optional. Minimum similarity a candidate needs to be kept. Defaults to 0.0.
    :param limit: Optional[int], optional. Maximum number of matches to return; None returns all of them. Defaults to None.
    :return: List[Match]. The kept candidates with their scores, best first.
    """
    if not 0.0 <= cutoff <= 1.0:
        raise ValueError("cutoff must be between 0 and 1")
    similarity = resolve_metric(metric)
    matches = [Match(text, similarity(query, text)) for text in set(candidates)]
    kept = sorted(match for match in matches if match.score >= cutoff)
    return kept if limit is None else kept[:limit]


def best_candidate(query: str, candidates: Iterable[str], metric: str = "lev") -> Optional[str]:
    """The single most similar candidate, or None when there are no candidates."""
    ranked = rank_candidates(query, candidates, metric=metric, limit=1)
    return ranked[0].text if ranked else None
