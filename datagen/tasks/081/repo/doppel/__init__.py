"""doppel: fuzzy recall of earlier search queries."""

from doppel.distance import levenshtein, similarity, transposition_distance
from doppel.history import QueryLog

__all__ = ["QueryLog", "levenshtein", "similarity", "transposition_distance"]
