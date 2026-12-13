"""Readers for word/TAG annotated text."""

from typing import List, Tuple


class MalformedTokenError(ValueError):
    """Raised when an annotated token has no word or no tag."""

    def __init__(self, token: str) -> None:
        super().__init__(f"expected word/TAG, got {token!r}")
        self.token = token


def parse_tagged_line(line: str) -> List[Tuple[str, str]]:
    """Split a line of space-separated word/TAG tokens; the tag follows the last slash."""
    pairs = []
    for token in line.split():
        word, slash, tag = token.rpartition("/")
        if not slash or not word or not tag:
            raise MalformedTokenError(token)
        pairs.append((word, tag))
    return pairs
