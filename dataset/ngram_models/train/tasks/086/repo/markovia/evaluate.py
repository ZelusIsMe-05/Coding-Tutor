"""Held-out evaluation of n-gram models."""

import math
from typing import Dict, Iterable, Sequence

from markovia.counts import NgramCounts
from markovia.errors import MarkoviaError, ZeroProbability
from markovia.smoothing import smoother_for
from markovia.text import pad_tokens


class EmptyHeldout(MarkoviaError):
    """Raised when a held-out set contains nothing to predict."""


def heldout_perplexity(counts: NgramCounts, sentences: Iterable[Sequence[str]],
                       smoothing: str = "laplace") -> float:
    """
    Computes the perplexity of an n-gram model on held-out sentences. The model is the given training counts combined with the smoothing method called smoothing, which is looked up the way the rest of the project looks smoothing methods up, so every registered name or alias is accepted and an unknown name raises the project's unknown-smoother error. Each sentence is padded exactly as training sentences are, and every token after the start padding, the end marker included, is predicted from the n-1 tokens before it, where n is the order of the counts. The perplexity is pooled over all predicted tokens of all sentences: 2 raised to minus the mean log2 probability. A prediction with probability zero raises the project's zero-probability error carrying the offending n-gram (context followed by the predicted token) as a tuple, and a held-out set without any sentence raises this module's empty-held-out error.

    Input-Output Arguments
    :param counts: NgramCounts. Training counts; their order fixes n.
    :param sentences: Iterable[Sequence[str]]. Held-out sentences, each a sequence of word tokens without markers.
    :param smoothing: str, optional. Name or alias of a registered smoothing method. Defaults to "laplace".
    :return: float. The pooled perplexity of the held-out sentences.
    """
    estimator = smoother_for(smoothing)
    order = counts.order
    log_sum = 0.0
    predicted = 0
    for sentence in sentences:
        tokens = pad_tokens(sentence, order)
        for i in range(order - 1, len(tokens)):
            context = tuple(tokens[i - order + 1:i])
            prob = estimator(counts, context, tokens[i])
            if prob <= 0.0:
                raise ZeroProbability(context + (tokens[i],))
            log_sum += math.log2(prob)
            predicted += 1
    if predicted == 0:
        raise EmptyHeldout("the held-out set has no sentence to evaluate")
    return 2.0 ** (-log_sum / predicted)


def compare_smoothers(counts: NgramCounts, sentences: Iterable[Sequence[str]],
                      names: Iterable[str]) -> Dict[str, float]:
    """Held-out perplexity under each named smoothing method, keyed by the given names."""
    sentences = [list(sentence) for sentence in sentences]
    return {name: heldout_perplexity(counts, sentences, name) for name in names}


def best_smoother(counts: NgramCounts, sentences: Iterable[Sequence[str]],
                  names: Iterable[str]) -> str:
    """Name of the smoothing method with the lowest held-out perplexity (first one on ties)."""
    scores = compare_smoothers(counts, sentences, names)
    if not scores:
        raise ValueError("no smoothing method to compare")
    return min(scores, key=scores.__getitem__)
