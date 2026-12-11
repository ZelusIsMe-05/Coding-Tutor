"""Bigram counts and per-token scoring with registered smoothing estimators."""

import math
from collections import Counter
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

SENTENCE_START = "<bos>"
SENTENCE_END = "<eos>"
_LIDSTONE_K = 0.1

Estimator = Callable[[Counter, Counter, str, str], float]
_ESTIMATORS: Dict[str, Estimator] = {}


class UnscorableBigram(ValueError):
    """Raised when the chosen estimator gives a bigram probability zero."""


def estimator(name: str) -> Callable[[Estimator], Estimator]:
    """Decorator that registers a bigram probability function under `name`."""
    def register(fn: Estimator) -> Estimator:
        _ESTIMATORS[name] = fn
        return fn
    return register


def pad(tokens: Sequence[str]) -> List[str]:
    """Lower-case the tokens and wrap them in one '<bos>' and one '<eos>' marker."""
    return [SENTENCE_START] + [token.lower() for token in tokens] + [SENTENCE_END]


def count_ngrams(sentences: Iterable[Sequence[str]]) -> Tuple[Counter, Counter]:
    """Unigram and bigram counts over padded sentences, boundary markers included."""
    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    for sentence in sentences:
        padded = pad(sentence)
        unigrams.update(padded)
        bigrams.update(zip(padded, padded[1:]))
    return unigrams, bigrams


def _predictable_types(unigrams: Counter) -> int:
    """Vocabulary size for smoothing: every unigram type except '<bos>', which is never predicted."""
    return len(unigrams) - (SENTENCE_START in unigrams)


@estimator("mle")
def _relative_frequency(unigrams: Counter, bigrams: Counter, prev: str, word: str) -> float:
    """Bigram count over history count; 0.0 for an unseen history."""
    history = unigrams[prev]
    return bigrams[(prev, word)] / history if history else 0.0


@estimator("laplace")
def _add_one(unigrams: Counter, bigrams: Counter, prev: str, word: str) -> float:
    """Add-one estimate over the predictable vocabulary."""
    return (bigrams[(prev, word)] + 1) / (unigrams[prev] + _predictable_types(unigrams))


@estimator("lidstone")
def _add_k(unigrams: Counter, bigrams: Counter, prev: str, word: str) -> float:
    """Add-k estimate with k = 0.1 over the predictable vocabulary."""
    vocab = _predictable_types(unigrams)
    return (bigrams[(prev, word)] + _LIDSTONE_K) / (unigrams[prev] + _LIDSTONE_K * vocab)


def surprisal_profile(unigrams: Counter, bigrams: Counter, tokens: Sequence[str],
                      method: str = "laplace") -> List[Tuple[str, float]]:
    """
    Scores a tokenized sentence token by token with a bigram model and returns the surprisal of every prediction in bits (minus the base-2 logarithm of its probability). The sentence is prepared exactly like the training sentences that produced the counts, so the profile covers each token in its prepared form and also the end-of-sentence marker, while the start marker is only used as context. Probabilities come from the smoothing method registered under the given name. An unregistered method raises ValueError naming it. If the method gives some bigram probability zero, the module's dedicated error for unscorable bigrams is raised instead of returning an infinite surprisal.

    Input-Output Arguments
    :param unigrams: Counter. Unigram counts of the training sentences, as produced by the module's counting function.
    :param bigrams: Counter. Bigram counts of the same sentences, keyed by (previous, next) pairs.
    :param tokens: Sequence[str]. The sentence to score, without boundary markers.
    :param method: str, optional. Name of the registered smoothing method. Defaults to "laplace".
    :return: List[Tuple[str, float]]. (token, surprisal in bits) for every predicted position, in order.
    """
    if method not in _ESTIMATORS:
        raise ValueError(f"unknown smoothing method {method!r}; choose from {sorted(_ESTIMATORS)}")
    estimate = _ESTIMATORS[method]
    padded = pad(tokens)
    profile: List[Tuple[str, float]] = []
    for prev, word in zip(padded, padded[1:]):
        probability = estimate(unigrams, bigrams, prev, word)
        if probability <= 0.0:
            raise UnscorableBigram(f"{method} gives P({word!r} | {prev!r}) = 0")
        profile.append((word, -math.log2(probability)))
    return profile


def total_bits(profile: Sequence[Tuple[str, float]]) -> float:
    """Sum of the surprisals in a profile."""
    return math.fsum(bits for _, bits in profile)
