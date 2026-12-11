"""Registry of backoff discount schemes, looked up by name or alias."""

from typing import Callable, Dict, List

Penalty = Callable[[int], float]

_REGISTRY: Dict[str, Penalty] = {}


class UnknownDiscount(KeyError):
    """Raised when a discount scheme name is not registered."""


def register(*names: str) -> Callable[[Penalty], Penalty]:
    """Decorator that registers a penalty function under one or more names (stored lower-case)."""

    def wrap(func: Penalty) -> Penalty:
        for name in names:
            _REGISTRY[name.lower()] = func
        return func

    return wrap


@register("stupid", "sb")
def _stupid(order: int) -> float:
    """Constant penalty of 0.4, whatever the order."""
    return 0.4


@register("steep")
def _steep(order: int) -> float:
    """Penalty of 1/order: backing off from a longer n-gram costs more."""
    return 1.0 / order


@register("gentle", "soft")
def _gentle(order: int) -> float:
    """Mild constant penalty of 0.8."""
    return 0.8


def resolve_discount(name: str) -> Penalty:
    """Return the penalty function registered under `name`, ignoring case and surrounding spaces.
    The function takes the order (length) of the n-gram being backed off from and returns a factor.
    Raises UnknownDiscount for names that are not registered."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise UnknownDiscount(name)
    return _REGISTRY[key]


def available_discounts() -> List[str]:
    """All registered names and aliases, sorted."""
    return sorted(_REGISTRY)
