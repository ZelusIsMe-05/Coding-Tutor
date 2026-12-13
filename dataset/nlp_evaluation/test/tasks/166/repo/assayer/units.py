"""Time and score units used across assayer.

Recognizer offsets and durations are counted in ticks of 100 nanoseconds, as in
the recognizer's JSON output. Reports show error rates as percentages.
"""

TICKS_PER_SECOND = 10_000_000


def ticks_to_seconds(ticks: int) -> float:
    """Convert a recognizer offset in 100-nanosecond ticks to seconds."""
    return ticks / TICKS_PER_SECOND


def seconds_to_ticks(seconds: float) -> int:
    """Convert seconds to the nearest whole number of 100-nanosecond ticks."""
    return round(seconds * TICKS_PER_SECOND)


def as_percent(fraction: float) -> float:
    """Express a rate such as 0.25 as a percentage rounded to two decimals (25.0)."""
    return round(fraction * 100, 2)
