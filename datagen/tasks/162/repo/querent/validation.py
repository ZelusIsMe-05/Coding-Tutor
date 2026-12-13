"""Validation of structured boolean queries.

Errors carry a stable `code` that the HTTP layer returns to API clients, so the
codes below must never change.
"""

from typing import Mapping

from querent.analysis import analyze_term

CLAUSES = ("must", "should", "must_not")


class QueryError(Exception):
    """A malformed query; `code` is the stable identifier sent to clients."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"[{code}] {detail}")
        self.code = code
        self.detail = detail


def check_clauses(query: Mapping[str, object]) -> None:
    """Validate a boolean query that maps clause names to lists of terms.

    Raises QueryError with code 'Q101' for a clause name other than must, should and
    must_not; 'Q102' when a clause is not a list or tuple of strings that keep some text
    after analysis (a bare string is rejected); 'Q103' when neither must nor should holds
    a term; 'Q104' when a term is, after analysis, both in must and in must_not.
    """
    for name in query:
        if name not in CLAUSES:
            raise QueryError("Q101", f"unknown clause {name!r}")
    for name, terms in query.items():
        if not isinstance(terms, (list, tuple)) or not all(
            isinstance(term, str) and analyze_term(term) for term in terms
        ):
            raise QueryError("Q102", f"clause {name!r} must be a list of non-empty terms")
    if not query.get("must") and not query.get("should"):
        raise QueryError("Q103", "a query needs at least one must or should term")
    required = {analyze_term(term) for term in query.get("must", ())}
    excluded = {analyze_term(term) for term in query.get("must_not", ())}
    clash = sorted(required & excluded)
    if clash:
        raise QueryError("Q104", f"terms both required and excluded: {', '.join(clash)}")
