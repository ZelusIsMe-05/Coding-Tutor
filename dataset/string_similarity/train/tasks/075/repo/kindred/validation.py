"""Argument checks used by kindred's public functions, so bad input fails the same way everywhere."""

import math
from numbers import Real

from kindred.errors import ParameterError


def require_fraction(name: str, value: object) -> float:
    """Return `value` as a float if it is a real number with 0 < value <= 1.

    Raises ParameterError with code "E_TYPE" for non-numbers (booleans included) and
    code "E_RANGE" for NaN or out-of-range numbers; the message starts with `name`.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ParameterError(f"{name} must be a number, got {type(value).__name__}", code="E_TYPE")
    number = float(value)
    if math.isnan(number) or not 0.0 < number <= 1.0:
        raise ParameterError(f"{name} must be in (0, 1], got {value!r}", code="E_RANGE")
    return number


def require_positive_int(name: str, value: object) -> int:
    """Return `value` if it is an int of at least 1; raise ParameterError "E_TYPE" or "E_RANGE" otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ParameterError(f"{name} must be an integer, got {type(value).__name__}", code="E_TYPE")
    if value < 1:
        raise ParameterError(f"{name} must be at least 1, got {value}", code="E_RANGE")
    return value
