"""Exception hierarchy shared by every kindred module."""

from typing import Optional


class KindredError(Exception):
    """Base class of kindred errors; `code` is a stable tag that callers and logs rely on."""

    code = "E_KINDRED"

    def __init__(self, message: str, code: Optional[str] = None) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ParameterError(KindredError, ValueError):
    """An argument passed to a public kindred function is invalid."""

    code = "E_PARAM"


class EncodingError(KindredError):
    """A string contains characters that a phonetic or keyboard model cannot handle."""

    code = "E_ENCODING"
