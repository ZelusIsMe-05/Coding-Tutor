"""Counting n-grams in tokenized sentences."""

from collections import Counter
from typing import Iterable, Sequence, Tuple

from gramjar.config import BOS, EOS

Ngram = Tuple[str, ...]


def pad(tokens: Sequence[str], n: int) -> list:
    """Add n-1 sentence-start markers in front and one sentence-end marker at the back."""
    return [BOS] * (n - 1) + list(tokens) + [EOS]


def count_ngrams(tokens: Sequence[str], n: int) -> Counter:
    """Count the n-grams of one padded sentence."""
    if n < 1:
        raise ValueError("n must be at least 1")
    padded = pad(tokens, n)
    return Counter(tuple(padded[i:i + n]) for i in range(len(padded) - n + 1))


def count_corpus(sentences: Iterable[Sequence[str]], n: int) -> Counter:
    """Sum the n-gram counts of many sentences."""
    total: Counter = Counter()
    for tokens in sentences:
        total.update(count_ngrams(tokens, n))
    return total
