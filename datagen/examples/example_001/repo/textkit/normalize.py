"""Text normalization helpers shared across textkit."""

from typing import Iterable, List


def fold_case(word: str) -> str:
    """Lower-case a word and drop every character that is not a letter or a digit."""
    return "".join(ch for ch in word.lower() if ch.isalnum())


def split_words(text: str) -> List[str]:
    """Split raw text on whitespace and normalize each piece with fold_case."""
    words = (fold_case(piece) for piece in text.split())
    return [w for w in words if w]


def unique_in_order(items: Iterable[str]) -> List[str]:
    """Return the items without duplicates, keeping their first-seen order."""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
