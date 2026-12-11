"""Conditional probability estimators and the registry that resolves their names.

An estimator is a function ``(count, context_total, vocab_size) -> float``: the
number of times a word followed a context, the number of times anything followed
that context, and the size of the model's vocabulary.
"""

import re
from typing import Callable, Dict, List

Estimator = Callable[[int, int, int], float]


class UnknownEstimator(KeyError):
    """Raised when a name does not resolve to a registered estimator."""


_REGISTRY: Dict[str, Estimator] = {}
_PRIMARY: List[str] = []


def _canonical(name: str) -> str:
    """Lower-case a name and drop spaces, hyphens and underscores."""
    return re.sub(r"[\s_-]+", "", name.lower())


def register(*names: str) -> Callable[[Estimator], Estimator]:
    """Decorator that files an estimator under a primary name and any aliases."""

    def wrap(fn: Estimator) -> Estimator:
        for name in names:
            _REGISTRY[_canonical(name)] = fn
        _PRIMARY.append(names[0])
        return fn

    return wrap


@register("mle", "ml", "relative frequency")
def maximum_likelihood(count: int, context_total: int, vocab_size: int) -> float:
    """Relative frequency count / context_total; 0.0 when the context was never seen."""
    return count / context_total if context_total else 0.0


@register("laplace", "add-one", "add1")
def laplace(count: int, context_total: int, vocab_size: int) -> float:
    """Add one to every count: (count + 1) / (context_total + vocab_size)."""
    return (count + 1) / (context_total + vocab_size)


@register("ele", "expected likelihood", "jeffreys-perks", "add-half")
def expected_likelihood(count: int, context_total: int, vocab_size: int) -> float:
    """Add one half to every count: (count + 0.5) / (context_total + 0.5 * vocab_size)."""
    return (count + 0.5) / (context_total + 0.5 * vocab_size)


def lookup_estimator(name: str) -> Estimator:
    """Resolve an estimator by its name or one of its aliases.

    Case, spaces, hyphens and underscores are ignored, so "Add-One", "add_one"
    and "ADD ONE" all find Laplace smoothing. Raises UnknownEstimator otherwise.
    """
    try:
        return _REGISTRY[_canonical(name)]
    except KeyError:
        raise UnknownEstimator(name) from None


def estimator_names() -> List[str]:
    """Primary names of every registered estimator, in registration order."""
    return list(_PRIMARY)
