"""Character-trigram similarity used to compare short records such as names and titles."""

from collections import Counter
from typing import Iterable, Optional, Tuple


def fold(text: str) -> str:
    """Lower-case the text and collapse every run of whitespace into a single space."""
    return " ".join(text.lower().split())


def char_trigrams(text: str) -> Counter:
    """Multiset of character trigrams of the folded text, padded with two leading spaces and one trailing space."""
    padded = f"  {fold(text)} "
    return Counter(padded[i:i + 3] for i in range(len(padded) - 2))


def trigram_dice(a: str, b: str) -> float:
    """Dice coefficient of the two trigram multisets: twice the shared count over the total count."""
    left, right = char_trigrams(a), char_trigrams(b)
    total = sum(left.values()) + sum(right.values())
    return 2 * sum((left & right).values()) / total


def closest(query: str, candidates: Iterable[str]) -> Optional[Tuple[str, float]]:
    """Return the candidate most similar to the query with its score, or None if there are none."""
    best = None
    for candidate in candidates:
        score = trigram_dice(query, candidate)
        if best is None or score > best[1]:
            best = (candidate, score)
    return best
