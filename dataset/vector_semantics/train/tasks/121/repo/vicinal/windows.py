"""Distance weighting schemes for symmetric context windows."""

from typing import Callable, Dict


def _check_offset(offset: int, window: int) -> None:
    if not 1 <= offset <= window:
        raise ValueError(f"offset {offset} lies outside a window of {window}")


def decay_weight(offset: int, window: int) -> float:
    """Linear decay: the adjacent word weighs 1.0 and each further step loses 1/window.

    So the word `window` positions away weighs 1/window. Raises ValueError unless
    1 <= offset <= window.
    """
    _check_offset(offset, window)
    return (window - offset + 1) / window


def flat_weight(offset: int, window: int) -> float:
    """Every position inside the window weighs 1.0."""
    _check_offset(offset, window)
    return 1.0


SCHEMES: Dict[str, Callable[[int, int], float]] = {
    "linear": decay_weight,
    "flat": flat_weight,
}


def scheme(name: str) -> Callable[[int, int], float]:
    """Look up a weighting scheme by name."""
    try:
        return SCHEMES[name]
    except KeyError:
        raise ValueError(f"unknown weighting scheme {name!r}") from None
