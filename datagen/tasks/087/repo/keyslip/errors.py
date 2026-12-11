"""Exceptions shared by the keyslip modules."""


class KeyslipError(Exception):
    """Base class for all keyslip errors."""


class UnexplainedTypo(KeyslipError, ValueError):
    """Raised when a typed word is not exactly one keystroke slip away from the intended word."""


class PairFormatError(KeyslipError):
    """Raised when a line of a typo corpus is not an 'intended<TAB>typed' pair."""

    def __init__(self, line_no: int, line: str) -> None:
        super().__init__(f"line {line_no}: expected 'intended<TAB>typed', got {line!r}")
        self.line_no = line_no
