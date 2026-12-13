"""Interpolated trigram language model over a closed vocabulary."""

import functools
import math
from collections import Counter
from typing import Callable, Iterable, List, Optional, Sequence


def requires_fit(method: Callable) -> Callable:
    """Decorator: raise RuntimeError when a query runs before the model was fitted."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not self._contexts:
            raise RuntimeError(f"{method.__name__}() needs a fitted model; call fit() first")
        return method(self, *args, **kwargs)

    return wrapper


class TrigramModel:
    """Counts padded n-grams up to order 3 and mixes their estimates with fixed weights."""

    BOS, EOS, UNK = "<s>", "</s>", "<unk>"
    MIN_COUNT = 2
    LAMBDAS = (0.5, 0.35, 0.15)  # trigram, bigram, unigram

    def __init__(self) -> None:
        self._vocab: frozenset = frozenset()
        self._grams: Counter = Counter()
        self._contexts: Counter = Counter()

    def fit(self, sentences: Iterable[Sequence[str]]) -> "TrigramModel":
        """Count every n-gram of order 1-3 that ends at a predicted token; rare words become UNK."""
        sentences = [list(s) for s in sentences]
        raw = Counter(w for s in sentences for w in s)
        self._vocab = frozenset(w for w, c in raw.items() if c >= self.MIN_COUNT)
        self._grams.clear()
        self._contexts.clear()
        for sent in sentences:
            tokens = [self.BOS, self.BOS] + [self._map(w) for w in sent] + [self.EOS]
            for i in range(2, len(tokens)):
                for size in range(3):
                    context = tuple(tokens[i - size:i])
                    self._contexts[context] += 1
                    self._grams[context + (tokens[i],)] += 1
        return self

    def _map(self, word: str) -> str:
        """Return the word if it is in the vocabulary or is a boundary marker, else UNK."""
        if word in self._vocab or word in (self.BOS, self.EOS):
            return word
        return self.UNK

    @requires_fit
    def _estimate(self, context: Sequence[str], word: str) -> Optional[float]:
        """Maximum-likelihood P(word | context) with rare words mapped to UNK; None if the context never occurred."""
        key = tuple(self._map(w) for w in context)
        seen = self._contexts[key]
        if not seen:
            return None
        return self._grams[key + (self._map(word),)] / seen

    def mixed_prob(self, history: Sequence[str], word: str) -> float:
        """
        Estimates the probability of a word given the words before it by mixing the model's trigram, bigram and unigram estimates with the model's fixed interpolation weights. Only the most recent words of the history matter. An order is left out of the mixture when the history is too short for it or when its context never occurred in training, and the weights of the orders that remain are rescaled so that they sum to one; an order whose context was seen but never followed by the word keeps its weight and contributes zero. Rare and unknown words are treated the same way as during training. Like every query on the model, it raises RuntimeError when the model has not been fitted.

        Input-Output Arguments
        :param self: TrigramModel. A fitted model that holds the n-gram statistics and the interpolation weights.
        :param history: Sequence[str]. The preceding words, oldest first. It may be shorter than two words or empty, and it is not padded with boundary markers.
        :param word: str. The word whose probability is estimated.
        :return: float. The interpolated probability, between 0 and 1.
        """
        recent = tuple(history)
        total = 0.0
        weight_used = 0.0
        for position, weight in enumerate(self.LAMBDAS):
            size = len(self.LAMBDAS) - 1 - position
            if size > len(recent):
                continue
            estimate = self._estimate(recent[len(recent) - size:], word)
            if estimate is None:
                continue
            total += weight * estimate
            weight_used += weight
        return total / weight_used if weight_used else 0.0

    def sentence_logprob(self, sentence: Sequence[str]) -> float:
        """Natural-log probability of a sentence, including its end marker."""
        tokens = [self.BOS, self.BOS] + list(sentence) + [self.EOS]
        total = 0.0
        for i in range(2, len(tokens)):
            p = self.mixed_prob(tokens[i - 2:i], tokens[i])
            total += math.log(p) if p > 0 else float("-inf")
        return total

    @property
    def vocabulary(self) -> List[str]:
        """Known words in sorted order, without boundary or unknown markers."""
        return sorted(self._vocab)
