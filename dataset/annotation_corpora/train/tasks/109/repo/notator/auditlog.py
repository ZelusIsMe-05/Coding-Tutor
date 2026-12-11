"""Reading the annotation tool's tab-separated audit log."""

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, Iterator, Optional

STAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class LogEntry:
    """One recorded action: who did what to which document, and when."""

    when: datetime
    user: str
    doc_id: str
    action: str


def parse_entry(line: str) -> Optional[LogEntry]:
    """Parse a 'YYYY-MM-DD HH:MM:SS<TAB>user<TAB>doc_id<TAB>action' line into a LogEntry.

    The entry's `when` is a datetime and `user` is the raw account name as logged.
    Returns None for blank lines and '#' comments; raises ValueError on malformed lines.
    """
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    fields = text.split("\t")
    if len(fields) != 4:
        raise ValueError(f"expected 4 tab-separated fields, got {len(fields)}: {line!r}")
    stamp, user, doc_id, action = (field.strip() for field in fields)
    return LogEntry(datetime.strptime(stamp, STAMP_FORMAT), user, doc_id, action)


def format_entry(entry: LogEntry) -> str:
    """Render an entry back into a log line (the inverse of parse_entry)."""
    return "\t".join((entry.when.strftime(STAMP_FORMAT), entry.user, entry.doc_id, entry.action))


def read_entries(lines: Iterable[str]) -> Iterator[LogEntry]:
    """Yield the entries of a log in file order, skipping lines that carry no action."""
    for line in lines:
        entry = parse_entry(line)
        if entry is not None:
            yield entry
