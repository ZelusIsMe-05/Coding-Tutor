"""Timestamps in the format the indexer stores them.

Publication times are integer ticks of 100 nanoseconds counted from 0001-01-01 00:00,
the crawler's native format, not Unix seconds.
"""

from datetime import datetime, timedelta

TICKS_PER_SECOND = 10_000_000
TICKS_PER_HOUR = 3600 * TICKS_PER_SECOND
_EPOCH = datetime(1, 1, 1)


def to_ticks(moment: datetime) -> int:
    """Ticks since 0001-01-01 for a naive datetime."""
    delta = moment - _EPOCH
    return (delta.days * 86_400 + delta.seconds) * TICKS_PER_SECOND + delta.microseconds * 10


def from_ticks(ticks: int) -> datetime:
    """Turn ticks back into a naive datetime, to the microsecond."""
    return _EPOCH + timedelta(microseconds=ticks // 10)


def ticks_to_hours(ticks: int) -> float:
    """Convert a duration in ticks (100 ns) to hours."""
    return ticks / TICKS_PER_HOUR
