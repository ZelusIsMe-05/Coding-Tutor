"""Exceptions raised by paradigma."""


class TableFormatError(ValueError):
    """A malformed inflection-table line. Build it as TableFormatError(lineno, reason);
    `lineno` is the 1-based line number, or 0 when the problem concerns the whole table."""

    def __init__(self, lineno: int, reason: str) -> None:
        super().__init__(f"line {lineno}: {reason}")
        self.lineno = lineno
        self.reason = reason
