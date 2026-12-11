"""Result records returned by trawler searches."""

from typing import NamedTuple, Tuple


class Hit(NamedTuple):
    """One ranked document: its id, its total BM25 score and the query terms it matched."""

    doc_id: str
    score: float
    terms: Tuple[str, ...]

    def coverage(self, query_size: int) -> float:
        """Fraction of the analyzed query terms that this hit matched."""
        if query_size <= 0:
            return 0.0
        return len(self.terms) / query_size
