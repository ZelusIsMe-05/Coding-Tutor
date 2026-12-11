"""N-gram language model whose smoothing methods are looked up by name."""

from __future__ import annotations

import math
from collections import Counter
from contextlib import contextmanager
from typing import Callable, Dict, Iterable, Iterator, List, Sequence, Set, Tuple

BOS = "<bos>"
EOS = "<eos>"

Smoother = Callable[["NgramModel", Tuple[str, ...], str], float]

_SMOOTHERS: Dict[str, Smoother] = {}
_ALIASES = {"add-one": "laplace", "mle": "unsmoothed", "add-half": "jeffreys-perks"}


class UnknownSmoother(KeyError):
    """Raised when a smoothing name is neither registered nor a known alias."""

    def __init__(self, name: str, known: Sequence[str]) -> None:
        super().__init__(name)
        self.name = name
        self.known = list(known)

    def __str__(self) -> str:
        return f"unknown smoothing {self.name!r}; known: {', '.join(self.known)}"


def register(name: str) -> Callable[[Smoother], Smoother]:
    """Decorator that registers a smoothing function under a lower-case name."""
    def decorate(fn: Smoother) -> Smoother:
        _SMOOTHERS[name.lower()] = fn
        return fn
    return decorate


def lookup_smoother(name: str) -> Smoother:
    """Resolve a smoothing name, case-insensitively and through aliases such as 'add-one',
    to a function ``fn(model, context, word) -> probability``; raise UnknownSmoother otherwise."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    try:
        return _SMOOTHERS[key]
    except KeyError:
        raise UnknownSmoother(name, sorted(_SMOOTHERS)) from None


@contextmanager
def registered(name: str, fn: Smoother) -> Iterator[Smoother]:
    """Register a smoother for the duration of a with-block, then restore the previous state."""
    key = name.lower()
    previous = _SMOOTHERS.get(key)
    _SMOOTHERS[key] = fn
    try:
        yield fn
    finally:
        if previous is None:
            del _SMOOTHERS[key]
        else:
            _SMOOTHERS[key] = previous


def pad_sentence(tokens: Sequence[str], order: int) -> List[str]:
    """Prefix order-1 BOS markers and append a single EOS marker."""
    return [BOS] * (order - 1) + list(tokens) + [EOS]


@register("unsmoothed")
def _unsmoothed(model: "NgramModel", context: Tuple[str, ...], word: str) -> float:
    seen = model.context_count(context)
    return model.count(context + (word,)) / seen if seen else 0.0


@register("laplace")
def _laplace(model: "NgramModel", context: Tuple[str, ...], word: str) -> float:
    return (model.count(context + (word,)) + 1) / (model.context_count(context) + model.vocab_size)


@register("jeffreys-perks")
def _jeffreys_perks(model: "NgramModel", context: Tuple[str, ...], word: str) -> float:
    return (model.count(context + (word,)) + 0.5) / (model.context_count(context) + 0.5 * model.vocab_size)


class NgramModel:
    """Counts n-grams of a fixed order over padded training sentences."""

    def __init__(self, order: int = 2) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self._order = order
        self._ngrams: Counter = Counter()
        self._contexts: Counter = Counter()
        self._vocab: Set[str] = set()

    def fit(self, sentences: Iterable[Sequence[str]]) -> "NgramModel":
        """Add the n-grams of every sentence; the vocabulary holds words and EOS, never BOS."""
        n = self._order
        for sentence in sentences:
            padded = pad_sentence(sentence, n)
            self._vocab.update(padded[n - 1:])
            for i in range(n - 1, len(padded)):
                gram = tuple(padded[i - n + 1:i + 1])
                self._ngrams[gram] += 1
                self._contexts[gram[:-1]] += 1
        return self

    def count(self, ngram: Tuple[str, ...]) -> int:
        return self._ngrams[ngram]

    def context_count(self, context: Tuple[str, ...]) -> int:
        return self._contexts[context]

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def cross_entropy(self, sentences: Iterable[Sequence[str]], smoothing: str = "laplace") -> float:
        """
        Computes the average number of bits per predicted token that the model needs to encode held-out sentences under a named smoothing method. The smoothing name is resolved the same way as everywhere else in the library, so registered aliases and plug-in methods are accepted and an unknown name raises the library's lookup error. Each sentence is padded exactly as during training, and every token after the start padding, including the end-of-sentence marker, is predicted from the tokens before it within the model's order. The losses are averaged over all predicted tokens of all sentences together, not per sentence. If any predicted token gets probability zero the result is infinite. Raises ValueError when there is no sentence to score.

        Input-Output Arguments
        :param self: NgramModel. A fitted model that provides the order and the counts used by the smoothing methods.
        :param sentences: Iterable[Sequence[str]]. Held-out sentences, each a sequence of tokens.
        :param smoothing: str, optional. Name of the smoothing method. Defaults to "laplace".
        :return: float. Cross-entropy in bits per token, or infinity.
        """
        prob = lookup_smoother(smoothing)
        total = 0.0
        predicted = 0
        for sentence in sentences:
            padded = pad_sentence(sentence, self._order)
            for i in range(self._order - 1, len(padded)):
                context = tuple(padded[i - self._order + 1:i])
                p = prob(self, context, padded[i])
                if p <= 0.0:
                    return math.inf
                total -= math.log2(p)
                predicted += 1
        if not predicted:
            raise ValueError("no sentence to score")
        return total / predicted

    def perplexity(self, sentences: Iterable[Sequence[str]], smoothing: str = "laplace") -> float:
        """Perplexity of held-out sentences, i.e. two to the power of the cross-entropy."""
        return 2.0 ** self.cross_entropy(sentences, smoothing)
