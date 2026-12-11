"""Exceptions raised by gistscore metrics."""


class EvaluationError(Exception):
    """Base class for problems with the data handed to a metric."""


class ShortReferenceError(EvaluationError):
    """A reference is too short to contain a single n-gram at the scorer's order.

    Built as ShortReferenceError(position); `position` is the reference's index in the
    list that was scored.
    """

    def __init__(self, position: int) -> None:
        super().__init__(f"reference #{position} has no n-gram to match against")
        self.position = position


class MismatchedCorpusError(EvaluationError):
    """Candidates and reference sets were given in different numbers."""

    def __init__(self, n_candidates: int, n_references: int) -> None:
        super().__init__(f"{n_candidates} candidates but {n_references} reference sets")
        self.n_candidates = n_candidates
        self.n_references = n_references
