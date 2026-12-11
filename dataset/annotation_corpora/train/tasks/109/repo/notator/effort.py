"""Annotator effort accounting, estimated from the annotation tool's audit log."""

from collections import defaultdict
from datetime import date, datetime, time, timedelta
from typing import Dict, Iterable, List, Mapping, Tuple

from notator.auditlog import parse_entry
from notator.roster import handle_for

# A pause longer than this means the annotator stepped away: the clock stops
# and the next action opens a new working session.
IDLE_CUTOFF = timedelta(minutes=12)

# The log stamps an action when it is saved, not when reading started, so the
# first action of every working session is credited with this much reading time.
WARMUP_CREDIT = timedelta(seconds=90)


def as_hours(delta: timedelta) -> float:
    """Express a duration in hours, rounded to two decimals."""
    return round(delta.total_seconds() / 3600, 2)


def billing_window(day: date, start_hour: int = 8,
                   length: timedelta = timedelta(hours=10)) -> Tuple[datetime, datetime]:
    """Start and end of the paid working window that opens at `start_hour` on `day`."""
    start = datetime.combine(day, time(hour=start_hour))
    return start, start + length


def lines_in_window(log_lines: Iterable[str], window: Tuple[datetime, datetime]) -> List[str]:
    """Keep the log lines whose action falls inside the half-open window [start, end)."""
    start, end = window
    kept = []
    for line in log_lines:
        entry = parse_entry(line)
        if entry is not None and start <= entry.when < end:
            kept.append(line)
    return kept


def combine(*reports: Mapping[str, timedelta]) -> Dict[str, timedelta]:
    """Add up several per-annotator effort reports."""
    total: Dict[str, timedelta] = defaultdict(timedelta)
    for report in reports:
        for who, spent in report.items():
            total[who] += spent
    return dict(total)


def annotator_effort(log_lines: Iterable[str]) -> Dict[str, timedelta]:
    """
    Estimates how long each annotator actively worked, from the lines of the annotation tool's audit log. Lines that carry no action (blank lines, comments) are ignored, and the same person is recognized under every spelling of their account name. Each annotator's actions are taken in time order, whatever the order of the lines. Consecutive actions that are close enough together belong to the same working session, and the time between them counts as work; a longer pause ends the session and is not counted. Every session, including a session made of a single action, is also credited with the project's fixed reading time for its first action.

    Input-Output Arguments
    :param log_lines: Iterable[str]. Raw lines of the audit log, in any order.
    :return: Dict[str, timedelta]. Active working time keyed by canonical annotator handle. Empty if the log holds no action.
    """
    stamps: Dict[str, List[datetime]] = defaultdict(list)
    for line in log_lines:
        entry = parse_entry(line)
        if entry is None:
            continue
        stamps[handle_for(entry.user)].append(entry.when)
    effort: Dict[str, timedelta] = {}
    for who, times in stamps.items():
        times.sort()
        spent = WARMUP_CREDIT
        for earlier, later in zip(times, times[1:]):
            gap = later - earlier
            spent += gap if gap <= IDLE_CUTOFF else WARMUP_CREDIT
        effort[who] = spent
    return effort


def effort_table(effort: Mapping[str, timedelta]) -> List[str]:
    """Format an effort report as 'handle  H.HH h' rows, busiest annotator first."""
    rows = sorted(effort.items(), key=lambda item: (-item[1], item[0]))
    return [f"{who:<12}{as_hours(spent):6.2f} h" for who, spent in rows]


def short_of(effort: Mapping[str, timedelta], expected: timedelta,
             tolerance: float = 0.25) -> List[str]:
    """Handles whose effort falls below `expected` by more than `tolerance` (a fraction)."""
    if not 0 <= tolerance < 1:
        raise ValueError("tolerance must be in [0, 1)")
    floor = expected * (1 - tolerance)
    return sorted(who for who, spent in effort.items() if spent < floor)
