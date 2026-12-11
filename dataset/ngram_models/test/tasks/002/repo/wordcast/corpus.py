"""Reading raw text into tokenized sentences for model training."""

import re
from typing import Iterable, Iterator, List

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize_line(line: str) -> List[str]:
    """Lower-case a line and return its word tokens (letters, digits, one inner apostrophe)."""
    return _TOKEN.findall(line.lower())


def read_sentences(lines: Iterable[str]) -> Iterator[List[str]]:
    """Yield one token list per non-blank line; lines starting with '#' are comments."""
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens = tokenize_line(stripped)
        if tokens:
            yield tokens
