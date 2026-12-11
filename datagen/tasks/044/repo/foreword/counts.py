"""N-gram counting with first-occurrence bookkeeping, shared by every foreword model."""

from typing import Dict, List, Sequence, Set, Tuple

BOS = "<s>"
EOS = "</s>"


class NgramCounts:
    """Counts how often each word follows each context of up to `order - 1` words."""

    def __init__(self, order: int = 3) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        # context tuple -> {word: [first_seen, count]}
        self._rows: Dict[Tuple[str, ...], Dict[str, List[int]]] = {}
        self._position = 0

    def add_sentence(self, words: Sequence[str]) -> None:
        """Count every word of a sentence, plus a closing EOS, after each suffix of its BOS-padded context.

        A word is counted once after the full context, once after each shorter suffix and once after ().
        """
        padded = [BOS] * (self.order - 1) + list(words) + [EOS]
        for i in range(self.order - 1, len(padded)):
            word = padded[i]
            for size in range(self.order):
                row = self._rows.setdefault(tuple(padded[i - size:i]), {})
                if word in row:
                    row[word][1] += 1
                else:
                    row[word] = [self._position, 1]
            self._position += 1

    def continuations(self, context: Tuple[str, ...]) -> Dict[str, Tuple[int, int]]:
        """Map every word seen right after `context` to a (first_seen, count) pair.

        first_seen is the running token position at which the word was first counted after this
        context, so a smaller value means earlier in training. An unseen context gives {}.
        """
        return {word: (first, count) for word, (first, count) in self._rows.get(context, {}).items()}

    def vocabulary(self) -> Set[str]:
        """Return every word counted so far, EOS included."""
        return set(self._rows.get((), {}))

    def tokens_seen(self) -> int:
        """Return how many tokens were counted, EOS markers included."""
        return self._position
