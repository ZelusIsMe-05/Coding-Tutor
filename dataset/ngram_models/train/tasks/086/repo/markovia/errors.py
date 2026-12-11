"""Exceptions raised by markovia."""

from typing import Iterable, Sequence


class MarkoviaError(Exception):
    """Base class of every error raised by markovia."""


class OrderError(MarkoviaError, ValueError):
    """An n-gram order smaller than 1 was requested."""

    def __init__(self, order: int) -> None:
        super().__init__(f"n-gram order must be at least 1, got {order}")
        self.order = order


class UnknownSmoother(MarkoviaError, LookupError):
    """A smoothing name that is not registered; `known` lists the registered names."""

    def __init__(self, name: str, known: Iterable[str]) -> None:
        self.name = name
        self.known = tuple(known)
        super().__init__(f"unknown smoothing method {name!r} (known: {', '.join(self.known)})")


class ZeroProbability(MarkoviaError):
    """A model assigned probability zero to an n-gram, stored as a tuple in `ngram`."""

    def __init__(self, ngram: Sequence[str]) -> None:
        self.ngram = tuple(ngram)
        super().__init__(f"zero probability for n-gram {' '.join(self.ngram)!r}")
