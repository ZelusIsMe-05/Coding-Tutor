"""TIMEX3 value notation for normalized temporal expressions."""

from datetime import date
from typing import Tuple

GRANULARITIES = ("day", "week", "month", "year")


def timex_value(day: date, granularity: str) -> str:
    """Write a date in TIMEX3 value notation at the given granularity.

    'day' -> '2024-03-05'; 'week' -> the ISO week '2024-W10', whose year is the ISO year
    (it differs from the calendar year for some days around New Year); 'month' -> '2024-03';
    'year' -> '2024'. Any other granularity raises ValueError.
    """
    if granularity == "day":
        return day.isoformat()
    if granularity == "week":
        iso_year, iso_week, _ = day.isocalendar()
        return f"{iso_year:04d}-W{iso_week:02d}"
    if granularity == "month":
        return f"{day.year:04d}-{day.month:02d}"
    if granularity == "year":
        return f"{day.year:04d}"
    raise ValueError(f"unknown granularity {granularity!r}")


def parse_timex_value(value: str) -> Tuple[date, str]:
    """Inverse of timex_value: the first day the value covers and its granularity."""
    if "-W" in value:
        year, week = value.split("-W")
        return date.fromisocalendar(int(year), int(week), 1), "week"
    parts = value.split("-")
    if len(parts) == 3:
        return date.fromisoformat(value), "day"
    if len(parts) == 2:
        return date(int(parts[0]), int(parts[1]), 1), "month"
    if len(parts) == 1 and parts[0].isdigit():
        return date(int(parts[0]), 1, 1), "year"
    raise ValueError(f"not a TIMEX3 date value: {value!r}")
