"""Smoothing schemes and the registry that maps model-file codes to them."""

from dataclasses import dataclass
from typing import Callable, Dict


class Smoother:
    """Turns raw counts into a conditional probability."""

    def prob(self, count: int, context_count: int, vocab_size: int) -> float:
        raise NotImplementedError


@dataclass(frozen=True)
class MaximumLikelihood(Smoother):
    """Relative frequency; a context never seen gives probability zero."""

    def prob(self, count: int, context_count: int, vocab_size: int) -> float:
        return count / context_count if context_count else 0.0


@dataclass(frozen=True)
class AddK(Smoother):
    """Additive (Lidstone) smoothing: (count + k) / (context_count + k * V); k = 1 is Laplace."""

    k: float = 1.0

    def prob(self, count: int, context_count: int, vocab_size: int) -> float:
        return (count + self.k) / (context_count + self.k * vocab_size)


_REGISTRY: Dict[int, Callable[[], Smoother]] = {}


def register(code: int, factory: Callable[[], Smoother]) -> None:
    """Make a smoother factory available under a one-byte model-file code."""
    if not 0 <= code <= 0xFF:
        raise ValueError("smoother codes must fit in one byte")
    if code in _REGISTRY:
        raise ValueError(f"smoother code {code} is already registered")
    _REGISTRY[code] = factory


def smoother_for(code: int) -> Smoother:
    """Build a fresh smoother for a model-file code; an unregistered code raises KeyError."""
    if code not in _REGISTRY:
        raise KeyError(f"no smoother registered under code {code}")
    return _REGISTRY[code]()


def code_for(smoother: Smoother) -> int:
    """Reverse lookup: the code whose factory builds a smoother equal to this one."""
    for code, factory in _REGISTRY.items():
        if factory() == smoother:
            return code
    raise KeyError(f"{smoother!r} has no registered code")


# Codes are part of the file format: never renumber an existing entry.
register(0, MaximumLikelihood)
register(1, AddK)                      # Laplace
register(7, lambda: AddK(k=0.5))       # Jeffreys-Perks ("expected likelihood")
