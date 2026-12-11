"""Count-based n-gram language model."""

from collections import Counter
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from gramvault.smoothing import Smoother

Ngram = Tuple[str, ...]


class NgramModel:
    """Fixed-order n-gram model: counts of full n-grams plus a smoothing scheme."""

    def __init__(self, order: int, vocab: Sequence[str], counts: Mapping[Ngram, int],
                 smoother: Smoother) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.vocab: Tuple[str, ...] = tuple(vocab)
        known = set(self.vocab)
        self.counts: Dict[Ngram, int] = {}
        for ngram, count in counts.items():
            if len(ngram) != order:
                raise ValueError(f"{ngram!r} does not have {order} words")
            if not known.issuperset(ngram):
                raise ValueError(f"{ngram!r} uses words outside the vocabulary")
            self.counts[tuple(ngram)] = count
        self.smoother = smoother
        self._context_totals: Counter = Counter()
        for ngram, count in self.counts.items():
            self._context_totals[ngram[:-1]] += count

    @classmethod
    def train(cls, sentences: Iterable[Sequence[str]], order: int,
              smoother: Smoother) -> "NgramModel":
        """Count the n-grams of tokenized sentences (no padding); the vocabulary is sorted."""
        counts: Counter = Counter()
        vocab = set()
        for sentence in sentences:
            vocab.update(sentence)
            for i in range(len(sentence) - order + 1):
                counts[tuple(sentence[i:i + order])] += 1
        return cls(order, sorted(vocab), counts, smoother)

    def prob(self, word: str, context: Sequence[str] = ()) -> float:
        """P(word | the last order-1 words of context) under the model's smoother."""
        n = self.order - 1
        history = tuple(context)[-n:] if n else ()
        if len(history) != n:
            raise ValueError(f"context needs at least {n} words")
        count = self.counts.get(history + (word,), 0)
        return self.smoother.prob(count, self._context_totals[history], len(self.vocab))
