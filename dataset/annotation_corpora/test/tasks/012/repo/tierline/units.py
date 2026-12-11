"""Time units of the corpus label files.

Label files follow the HTK convention: every boundary is an integer number of
100-nanosecond units, so one second is 10,000,000 units.
"""

UNITS_PER_SECOND = 10_000_000
UNITS_PER_MS = UNITS_PER_SECOND // 1000


def htk_to_ms(units: int) -> int:
    """Convert a stored time in 100-ns units to whole milliseconds, rounding halves up.

    Raises ValueError for a negative time.
    """
    if units < 0:
        raise ValueError(f"time {units} is negative")
    return (units + UNITS_PER_MS // 2) // UNITS_PER_MS


def ms_to_htk(ms: int) -> int:
    """Convert whole milliseconds to the 100-ns units written to label files."""
    if ms < 0:
        raise ValueError(f"time {ms} ms is negative")
    return ms * UNITS_PER_MS


def htk_to_seconds(units: int) -> float:
    """Convert a stored time in 100-ns units to seconds, without rounding."""
    return units / UNITS_PER_SECOND
