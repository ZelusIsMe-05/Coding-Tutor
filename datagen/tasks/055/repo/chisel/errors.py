"""Exception hierarchy for chisel."""


class ChiselError(Exception):
    """Base class for every error raised by chisel."""


class UndecodableInput(ChiselError, UnicodeError):
    """Raw bytes could not be decoded with any of the supported encodings."""


class TokenLimitExceeded(ChiselError):
    """Tokenizing produced more tokens than the caller allowed."""

    def __init__(self, limit: int, count: int) -> None:
        super().__init__(f"text produced {count} tokens, but the limit is {limit}")
        self.limit = limit
        self.count = count
