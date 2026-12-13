"""Timecode formatting for transcript exports."""

from datetime import timedelta


def format_timecode(offset: timedelta) -> str:
    """Format an offset from the recording start as HH:MM:SS,mmm (SubRip style)."""
    total_ms = offset // timedelta(milliseconds=1)
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    seconds, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def parse_timecode(text: str) -> timedelta:
    """Parse an HH:MM:SS,mmm timecode back into an offset."""
    clock, _, millis = text.partition(",")
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    return timedelta(hours=hours, minutes=minutes, seconds=seconds, milliseconds=int(millis or 0))
