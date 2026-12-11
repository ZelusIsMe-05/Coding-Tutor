"""Impact-ordered inverted index.

Posting lists are sorted by descending term frequency rather than by document id, so a
top-k scan can stop as soon as the remaining postings cannot change the result.
"""

from collections import Counter
from typing import Dict, List, Sequence, Tuple

# One posting: (term_frequency, doc_id). The frequency comes first because lists are
# ordered by impact, not by document.
Posting = Tuple[int, int]


class ImpactIndex:
    """Inverted index whose posting lists are kept in impact order."""

    def __init__(self) -> None:
        self._postings: Dict[str, List[Posting]] = {}
        self._lengths: List[int] = []

    def add(self, terms: Sequence[str]) -> int:
        """Index one analyzed document and return its id; ids are 0, 1, 2, ... in insertion order."""
        doc_id = len(self._lengths)
        self._lengths.append(len(terms))
        for term, tf in Counter(terms).items():
            plist = self._postings.setdefault(term, [])
            plist.append((tf, doc_id))
            plist.sort(key=lambda posting: (-posting[0], posting[1]))
        return doc_id

    def postings(self, term: str) -> List[Posting]:
        """Posting list of an analyzed term as (term_frequency, doc_id) tuples, highest
        frequency first and ties by doc id; empty for an unknown term."""
        return list(self._postings.get(term, ()))

    def doc_length(self, doc_id: int) -> int:
        """Number of analyzed terms in a document."""
        return self._lengths[doc_id]

    def vocabulary(self) -> List[str]:
        """All indexed terms, sorted."""
        return sorted(self._postings)

    def __len__(self) -> int:
        """Number of indexed documents."""
        return len(self._lengths)
