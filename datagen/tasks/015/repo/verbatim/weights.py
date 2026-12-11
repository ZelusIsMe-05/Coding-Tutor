"""Evidence weights: how much a shared word says about two passages being the same text."""

from typing import Iterable

STOPWORDS = frozenset({
    "a", "an", "and", "as", "at", "be", "but", "by", "for", "from", "had", "has",
    "have", "he", "her", "his", "i", "in", "is", "it", "its", "of", "on", "or",
    "she", "that", "the", "their", "they", "this", "to", "was", "we", "were",
    "which", "with", "you",
})


def token_weight(word: str) -> float:
    """Evidence weight of a folded word: numbers count 2.0, stopwords 0.25, any other word 1.0.

    Figures and dates rarely coincide by chance, while function words almost always do.
    """
    if word.isdigit():
        return 2.0
    if word in STOPWORDS:
        return 0.25
    return 1.0


def total_weight(words: Iterable[str]) -> float:
    """Sum of the evidence weights of the given folded words."""
    return sum(token_weight(word) for word in words)
