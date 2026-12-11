"""Inverted index with trailing-wildcard query expansion, e.g. ``inform*``."""

import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple

_TERM = re.compile(r"[a-z0-9]+")


class WildcardIndex:
    """Inverted index over short documents that can expand prefix patterns into indexed terms."""

    class NoExpansion(LookupError):
        """Raised when a wildcard pattern matches no indexed term."""

    def __init__(self) -> None:
        # term -> ids of the documents that contain it
        self._postings: Dict[str, Set[str]] = defaultdict(set)
        self._texts: Dict[str, str] = {}

    def add(self, doc_id: str, text: str) -> None:
        """Index a document; its terms are the lower-cased alphanumeric runs of the text."""
        if doc_id in self._texts:
            raise ValueError(f"document {doc_id!r} is already indexed")
        self._texts[doc_id] = text
        for term in _TERM.findall(text.lower()):
            self._postings[term].add(doc_id)

    def __len__(self) -> int:
        return len(self._texts)

    def document_frequency(self, term: str) -> int:
        """Number of indexed documents that contain the term."""
        return len(self._postings.get(term.lower(), ()))

    def _expansion_order(self, term: str) -> Tuple[int, int, str]:
        """Sort key for expanded terms: more documents first, then shorter terms, then alphabetical."""
        return (-len(self._postings[term]), len(term), term)

    def expand(self, pattern: str, limit: int = 5) -> List[str]:
        """
        Expands a trailing-wildcard pattern such as ``inform*`` into the indexed terms that start with its prefix. The prefix is matched case-insensitively. The matching terms are ranked in the index's expansion order: terms found in more documents come first, and ties are settled by the index's own tie-break rule. A pattern that does not end with ``*`` is rejected with a ValueError, and a prefix that matches no indexed term raises the index's own no-expansion error rather than returning an empty list.

        Input-Output Arguments
        :param self: WildcardIndex. The index that holds the postings of every indexed term.
        :param pattern: str. A term prefix followed by a single trailing ``*``.
        :param limit: int, optional. The maximum number of terms to return. Defaults to 5.
        :return: List[str]. The best-ranked matching terms, best first.
        """
        if not pattern.endswith("*"):
            raise ValueError(f"not a wildcard pattern: {pattern!r}")
        prefix = pattern[:-1].lower()
        matches = [term for term in self._postings if term.startswith(prefix)]
        if not matches:
            raise self.NoExpansion(pattern)
        matches.sort(key=self._expansion_order)
        return matches[:limit]

    def search(self, pattern: str) -> List[str]:
        """Ids of the documents that contain any expansion of the pattern, sorted."""
        hits: Set[str] = set()
        for term in self.expand(pattern, limit=len(self._postings)):
            hits |= self._postings[term]
        return sorted(hits)
