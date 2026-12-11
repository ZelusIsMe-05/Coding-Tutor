"""Smoothed conditional probability estimators and the registry that names them.

An estimator is a function ``estimator(counts, context, word) -> float`` giving
P(word | context) from NgramCounts. Estimators are registered under one or more
names; callers look them up by name instead of importing them.
"""

from typing import Callable, Dict, List, Tuple

from markovia.counts import NgramCounts
from markovia.errors import UnknownSmoother

Estimator = Callable[[NgramCounts, Tuple[str, ...], str], float]

_REGISTRY: Dict[str, Estimator] = {}


def _canonical(name: str) -> str:
    """Lower-case a smoother name and spell '_' and spaces as '-'."""
    return name.strip().lower().replace("_", "-").replace(" ", "-")


def register(*names: str) -> Callable[[Estimator], Estimator]:
    """Decorator that files an estimator under every given name."""
    def decorate(estimator: Estimator) -> Estimator:
        for name in names:
            _REGISTRY[_canonical(name)] = estimator
        return estimator
    return decorate


def smoother_for(name: str) -> Estimator:
    """Resolve a smoothing name or alias to its estimator(counts, context, word) function.

    Lookup ignores case and accepts '_' or ' ' in place of '-'. Unknown names raise UnknownSmoother.
    """
    try:
        return _REGISTRY[_canonical(name)]
    except KeyError:
        raise UnknownSmoother(name, sorted(_REGISTRY)) from None


def available() -> List[str]:
    """All registered names and aliases, sorted."""
    return sorted(_REGISTRY)


@register("mle", "unsmoothed")
def maximum_likelihood(counts: NgramCounts, context: Tuple[str, ...], word: str) -> float:
    """Relative frequency c(context + word) / c(context); 0.0 when the context was never seen."""
    total = counts.context_count(context)
    return counts.count(context + (word,)) / total if total else 0.0


@register("laplace", "add-one")
def laplace(counts: NgramCounts, context: Tuple[str, ...], word: str) -> float:
    """Add-one estimate (c(context + word) + 1) / (c(context) + V), V = counts.vocab_size."""
    return (counts.count(context + (word,)) + 1) / (counts.context_count(context) + counts.vocab_size)


@register("lidstone", "add-half", "jeffreys-perks")
def lidstone(counts: NgramCounts, context: Tuple[str, ...], word: str) -> float:
    """Add-k estimate with k = 0.5: (c(context + word) + 0.5) / (c(context) + 0.5 * V)."""
    k = 0.5
    return (counts.count(context + (word,)) + k) / (counts.context_count(context) + k * counts.vocab_size)
