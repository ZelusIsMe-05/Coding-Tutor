"""Backoff scoring of word sequences over counted n-grams."""

import math
from typing import Iterable, List, Sequence, Tuple

from backstep.counts import NgramCounts
from backstep.discounts import resolve_discount


def history(words: Sequence[str], position: int, order: int) -> Tuple[str, ...]:
    """The n-gram that ends at `position` and holds at most `order` words."""
    start = max(0, position - order + 1)
    return tuple(words[start:position + 1])


def backoff_score(counts: NgramCounts, ngram: Tuple[str, ...], discount: str = "stupid") -> float:
    """
    Scores the last word of an n-gram given the words before it, backing off to shorter contexts when the full n-gram was never seen. A seen n-gram scores its count divided by the count of its context (a single word is divided by the number of tokens in the corpus). An unseen n-gram scores the discount scheme's penalty for backing off from an n-gram of its length, times the score of the same n-gram without its first word; an unseen single word scores 0.0. The discount scheme is looked up by name in the project's discount registry, so an unknown name raises the registry's own error. Raises ValueError for an empty n-gram.

    Input-Output Arguments
    :param counts: NgramCounts. The n-gram counts of the training corpus.
    :param ngram: Tuple[str, ...]. The context words followed by the word to score.
    :param discount: str, optional. The name of the backoff discount scheme. Defaults to "stupid".
    :return: float. The backoff score of the last word, which is not necessarily a normalized probability.
    """
    if not ngram:
        raise ValueError("ngram must contain at least one word")
    penalty = resolve_discount(discount)
    hits = counts.count(ngram)
    if hits:
        return hits / counts.count(ngram[:-1])
    if len(ngram) == 1:
        return 0.0
    return penalty(len(ngram)) * backoff_score(counts, ngram[1:], discount)


def sentence_score(counts: NgramCounts, words: Sequence[str], order: int = 3,
                   discount: str = "stupid") -> float:
    """Sum of the natural-log backoff scores of every word; -inf as soon as one word scores 0."""
    total = 0.0
    for position in range(len(words)):
        score = backoff_score(counts, history(words, position, order), discount)
        if score == 0.0:
            return -math.inf
        total += math.log(score)
    return total


def best_next(counts: NgramCounts, context: Sequence[str], candidates: Iterable[str],
              discount: str = "stupid") -> List[Tuple[str, float]]:
    """Score every candidate as the word after `context`, best first, ties alphabetical."""
    scored = [(word, backoff_score(counts, tuple(context) + (word,), discount)) for word in candidates]
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))
