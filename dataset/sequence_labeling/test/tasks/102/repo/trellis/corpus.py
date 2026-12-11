"""Readers for tagged corpora in the one-sentence-per-line word/TAG format."""

from typing import Iterable, Iterator, List, Tuple

Token = Tuple[str, str]  # (word, tag)


def parse_tagged_line(line: str, sep: str = "/") -> List[Token]:
    """Parse 'word/TAG word/TAG' into tokens; the tag follows the last separator of each piece."""
    tokens = []
    for piece in line.split():
        word, _, tag = piece.rpartition(sep)
        tokens.append((word, tag))
    return tokens


def read_sentences(lines: Iterable[str], sep: str = "/") -> Iterator[List[Token]]:
    """Yield one token list per non-blank line, skipping lines that start with '#'."""
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            yield parse_tagged_line(stripped, sep)
