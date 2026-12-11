"""Counting n-grams of every order up to a maximum over padded sentences."""

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from chainlet.settings import BOS, EOS, MAX_ORDER

Context = Tuple[str, ...]


def pad_sentence(tokens: Sequence[str], order: int) -> List[str]:
    """Surround a sentence with order-1 start markers and a single end marker."""
    return [BOS] * (order - 1) + list(tokens) + [EOS]


class NGramCounter:
    """Counts how often each word follows each context, for orders 1..max_order."""

    def __init__(self, max_order: int = MAX_ORDER) -> None:
        if max_order < 1:
            raise ValueError("max_order must be at least 1")
        self.max_order = max_order
        self.sentences = 0
        self._table: Dict[Context, Counter] = defaultdict(Counter)

    @classmethod
    def from_sentences(cls, sentences: Iterable[Sequence[str]], max_order: int = MAX_ORDER) -> "NGramCounter":
        """Build a counter from tokenized sentences."""
        counter = cls(max_order)
        for tokens in sentences:
            counter.add_sentence(tokens)
        return counter

    def add_sentence(self, tokens: Sequence[str]) -> None:
        """Count every n-gram of one padded sentence; start markers are never counted as words."""
        padded = pad_sentence(tokens, self.max_order)
        for i in range(self.max_order - 1, len(padded)):
            for order in range(1, self.max_order + 1):
                context = tuple(padded[i - order + 1:i])
                self._table[context][padded[i]] += 1
        self.sentences += 1

    def followers(self, history: Sequence[str], order: int) -> Dict[str, int]:
        """Counts of the words seen after the last order-1 words of history.

        A history shorter than order-1 words is left-padded with start markers, the same
        way sentences are padded when counted. Order 1 ignores the history entirely.
        """
        if not 1 <= order <= self.max_order:
            raise ValueError(f"order must be between 1 and {self.max_order}")
        padded = [BOS] * (order - 1) + list(history)
        context = tuple(padded[len(padded) - order + 1:])
        return dict(self._table.get(context, ()))

    def vocabulary(self) -> List[str]:
        """Every word counted at least once, including the end marker, sorted."""
        return sorted(self._table.get((), ()))

    def __len__(self) -> int:
        """Number of distinct contexts seen, across all orders."""
        return len(self._table)
