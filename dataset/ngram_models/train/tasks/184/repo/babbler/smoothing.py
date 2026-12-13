"""Smoothed conditional probabilities and the registry that names them.

A smoother is a callable `(table, history, word) -> float` that gives
P(word | history) from an NgramTable. Configuration files and command-line
options refer to smoothers by name, so names are always turned into smoothers
through `resolve_smoother`.
"""

from typing import TYPE_CHECKING, Callable, Dict, List, Sequence

if TYPE_CHECKING:
    from babbler.ngrams import NgramTable

Smoother = Callable[["NgramTable", Sequence[str], str], float]

_REGISTRY: Dict[str, Smoother] = {}
_FAMILIES: Dict[str, Callable[[float], Smoother]] = {}
_ALIASES = {
    "ml": "mle",
    "max-likelihood": "mle",
    "add-one": "laplace",
    "add1": "laplace",
    "add-k": "lidstone",
}


class UnknownSmoother(LookupError):
    """A smoother name that the registry cannot resolve."""


def register(name: str, smoother: Smoother) -> None:
    """Make a smoother available under a lower-case name."""
    _REGISTRY[name.lower()] = smoother


def mle(table: "NgramTable", history: Sequence[str], word: str) -> float:
    """Maximum-likelihood estimate; 0.0 when the history's context was never seen."""
    counts = table.continuations(history)
    total = sum(counts.values())
    return counts[word] / total if total else 0.0


def lidstone(k: float) -> Smoother:
    """Build an add-k smoother: (count + k) / (total + k * V), V = size of the table's vocabulary."""
    def smoother(table: "NgramTable", history: Sequence[str], word: str) -> float:
        counts = table.continuations(history)
        return (counts[word] + k) / (sum(counts.values()) + k * len(table.vocabulary))
    return smoother


register("mle", mle)
register("laplace", lidstone(1.0))
_FAMILIES["lidstone"] = lidstone


def resolve_smoother(spec: str) -> Smoother:
    """Turn a smoother name from configuration into a smoother.

    Case and surrounding spaces are ignored and aliases are followed ('add-one' and
    'add1' -> 'laplace', 'ml' -> 'mle'); 'lidstone:K' (or 'add-k:K') builds an add-K
    smoother. Raises UnknownSmoother for anything else, including a bad or non-positive K.
    """
    name = spec.strip().lower()
    name = _ALIASES.get(name, name)
    if name in _REGISTRY:
        return _REGISTRY[name]
    family, sep, param = name.partition(":")
    family = _ALIASES.get(family, family)
    if sep and family in _FAMILIES:
        try:
            k = float(param)
        except ValueError:
            raise UnknownSmoother(spec) from None
        if k > 0:
            return _FAMILIES[family](k)
    raise UnknownSmoother(spec)


def available() -> List[str]:
    """Sorted names that resolve_smoother accepts without a parameter."""
    return sorted(set(_REGISTRY) | {alias for alias, name in _ALIASES.items() if name in _REGISTRY})
