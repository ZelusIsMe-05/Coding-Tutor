"""Registry of string similarity measures, all scaled to [0, 1]."""

from typing import Callable, Dict, List, Set

Similarity = Callable[[str, str], float]

_REGISTRY: Dict[str, Similarity] = {}


class UnknownMetric(LookupError):
    """Raised when a similarity measure name is not registered."""


def register(*names: str) -> Callable[[Similarity], Similarity]:
    """Register a similarity function under one or more lower-case names."""

    def decorate(fn: Similarity) -> Similarity:
        for name in names:
            _REGISTRY[name] = fn
        return fn

    return decorate


def _levenshtein(a: str, b: str) -> int:
    """Classic edit distance with unit costs for insertion, deletion and substitution."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _bigrams(s: str) -> Set[str]:
    """Set of adjacent character pairs; a one-character string is its own bigram."""
    pairs = {s[i:i + 2] for i in range(len(s) - 1)}
    return pairs or ({s} if s else set())


@register("levenshtein", "lev", "edit")
def edit_similarity(a: str, b: str) -> float:
    """1 - edit distance / length of the longer string (1.0 for two empty strings)."""
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - _levenshtein(a, b) / longest


@register("dice", "bigram", "sorensen")
def dice_similarity(a: str, b: str) -> float:
    """Sorensen-Dice coefficient of the two strings' character-bigram sets."""
    x, y = _bigrams(a), _bigrams(b)
    if not x and not y:
        return 1.0
    return 2 * len(x & y) / (len(x) + len(y))


@register("prefix")
def prefix_similarity(a: str, b: str) -> float:
    """Length of the common prefix divided by the length of the longer string."""
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    shared = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        shared += 1
    return shared / longest


def available_metrics() -> List[str]:
    """All registered names and aliases, sorted."""
    return sorted(_REGISTRY)


def resolve_metric(name: str) -> Similarity:
    """Return the similarity function registered under name or one of its aliases.

    Case and surrounding whitespace are ignored. Raises UnknownMetric for names
    that are not registered.
    """
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise UnknownMetric(f"unknown metric {name!r}; known: {', '.join(available_metrics())}")
    return _REGISTRY[key]
