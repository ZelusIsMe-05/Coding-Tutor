"""Argument validation shared by the counting and lookup code."""

from vectura.errors import VecturaError

MAX_WINDOW = 6


def check_window(window: int) -> int:
    """Return the window unchanged.

    Raises VecturaError with code 'window-not-int' for non-integers and
    'window-out-of-range' unless 1 <= window <= MAX_WINDOW.
    """
    if isinstance(window, bool) or not isinstance(window, int):
        raise VecturaError("window-not-int", f"window must be an int, got {type(window).__name__}")
    if not 1 <= window <= MAX_WINDOW:
        raise VecturaError("window-out-of-range", f"window must be between 1 and {MAX_WINDOW}, got {window}")
    return window


def check_k(k: int) -> int:
    """Return k unchanged; raise VecturaError 'k-not-positive' when k is below 1."""
    if k < 1:
        raise VecturaError("k-not-positive", f"k must be at least 1, got {k}")
    return k
