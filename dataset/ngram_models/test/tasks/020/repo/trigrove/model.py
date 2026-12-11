"""Count-based n-gram model that predicts with longest-context backoff."""

from collections import Counter, defaultdict
from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

from trigrove.cleaning import clean_tokens

BOS = "<s>"

Context = Tuple[str, ...]


class NgramModel:
    """Counts which words follow every context of 1 to order-1 words."""

    def __init__(self, order: int = 3) -> None:
        if order < 2:
            raise ValueError("order must be at least 2")
        self.order = order
        self._followers: Dict[Context, Counter] = defaultdict(Counter)
        self._sentences = 0

    def fit(self, sentences: Iterable[str]) -> "NgramModel":
        """Clean and count every sentence; each sentence starts with order-1 <s> markers."""
        for sentence in sentences:
            tokens = clean_tokens(sentence)
            if not tokens:
                continue
            padded = [BOS] * (self.order - 1) + tokens
            for i in range(self.order - 1, len(padded)):
                for size in range(1, self.order):
                    self._followers[tuple(padded[i - size:i])][padded[i]] += 1
            self._sentences += 1
        return self

    def followers(self, context: Sequence[str]) -> Counter:
        """Return a copy of the counts of words seen right after exactly this context."""
        return Counter(self._followers.get(tuple(context), {}))

    def best_next(self, history: Sequence[str]) -> Optional[str]:
        """Predict the word that follows a history of cleaned tokens.

        The history is left-padded with <s>; its longest suffix (at most order-1 tokens) seen
        in training decides. The most frequent follower wins and ties go to the alphabetically
        first word. Returns None when not even the last token was seen as a context.
        """
        padded = [BOS] * (self.order - 1) + list(history)
        for size in range(self.order - 1, 0, -1):
            counts = self._followers.get(tuple(padded[-size:]))
            if counts:
                return min(counts, key=lambda word: (-counts[word], word))
        return None

    def vocabulary(self) -> Set[str]:
        """Every word the model has seen as a follower."""
        return {word for counts in self._followers.values() for word in counts}

    def __len__(self) -> int:
        return self._sentences
