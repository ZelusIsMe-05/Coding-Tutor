"""Exceptions raised by cleaver."""


class CleaverError(Exception):
    """Base class for every error raised by cleaver."""


class SpecialCaseError(CleaverError):
    """A special-case entry whose pieces do not spell out the word they split."""

    def __init__(self, word: str, spelled: str) -> None:
        super().__init__(f"pieces spell {spelled!r}, not {word!r}")
        self.word = word
        self.spelled = spelled


class TokenLimitError(CleaverError):
    """The text needs more tokens than the caller allowed.

    Built as TokenLimitError(limit, offset): `limit` is the number of tokens the
    caller allowed and `offset` the character offset of the chunk that went over it.
    """

    def __init__(self, limit: int, offset: int) -> None:
        super().__init__(f"more than {limit} tokens (limit reached at offset {offset})")
        self.limit = limit
        self.offset = offset
