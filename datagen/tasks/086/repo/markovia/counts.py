"""N-gram and context counts collected from padded training sentences."""

from collections import Counter
from typing import Iterable, Sequence, Set, Tuple

from markovia.errors import OrderError
from markovia.text import pad_tokens

Ngram = Tuple[str, ...]


class NgramCounts:
    """Counts of n-grams of one fixed order, of their contexts and of predictable tokens."""

    def __init__(self, order: int) -> None:
        if order < 1:
            raise OrderError(order)
        self.order = order
        self._ngrams: Counter = Counter()
        self._contexts: Counter = Counter()
        self._vocab: Set[str] = set()

    @classmethod
    def from_sentences(cls, sentences: Iterable[Sequence[str]], order: int) -> "NgramCounts":
        """Build counts of the given order from tokenized training sentences."""
        counts = cls(order)
        counts.update(sentences)
        return counts

    def update(self, sentences: Iterable[Sequence[str]]) -> None:
        """Pad each sentence and count every n-gram whose last token is not a start marker."""
        n = self.order
        for sentence in sentences:
            tokens = pad_tokens(sentence, n)
            for i in range(n - 1, len(tokens)):
                context = tuple(tokens[i - n + 1:i])
                self._ngrams[context + (tokens[i],)] += 1
                self._contexts[context] += 1
                self._vocab.add(tokens[i])

    def count(self, ngram: Ngram) -> int:
        """How often the full n-gram was seen."""
        return self._ngrams[tuple(ngram)]

    def context_count(self, context: Ngram) -> int:
        """How often the (n-1)-token context was followed by any token."""
        return self._contexts[tuple(context)]

    @property
    def vocab_size(self) -> int:
        """Number of distinct tokens that were predicted in training (words and the end marker)."""
        return len(self._vocab)

    def followers(self, context: Ngram) -> Counter:
        """Counts of the tokens seen right after a context."""
        context = tuple(context)
        return Counter({ngram[-1]: c for ngram, c in self._ngrams.items() if ngram[:-1] == context})
