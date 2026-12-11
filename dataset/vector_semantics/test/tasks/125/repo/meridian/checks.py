"""Validation helpers shared by meridian's probes and loaders."""

import math
from typing import Container, Iterable, Sequence, Tuple


class WordSetError(ValueError):
    """A probe word set cannot be used; `code` says why (WS01, WS02 or WS03)."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def check_word_set(words: Sequence[str], known: Container[str], minimum: int = 3) -> None:
    """Raise WordSetError for the first problem found, checked in this order: WS01 fewer than
    `minimum` words, WS02 a repeated word, WS03 words missing from `known` (all listed, input order)."""
    if len(words) < minimum:
        raise WordSetError("WS01", f"need at least {minimum} words, got {len(words)}")
    seen = set()
    for word in words:
        if word in seen:
            raise WordSetError("WS02", f"{word!r} is given more than once")
        seen.add(word)
    missing = [word for word in words if word not in known]
    if missing:
        raise WordSetError("WS03", "not in the table: " + ", ".join(missing))


def check_values(word: str, values: Iterable[float], width: int) -> Tuple[float, ...]:
    """Convert a word's values to a float tuple, rejecting a wrong width or non-finite numbers."""
    vector = tuple(float(v) for v in values)
    if len(vector) != width:
        raise ValueError(f"{word!r}: expected {width} values, got {len(vector)}")
    if not all(math.isfinite(v) for v in vector):
        raise ValueError(f"{word!r}: values must be finite")
    return vector
