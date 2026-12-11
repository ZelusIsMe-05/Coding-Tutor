"""Count n-grams of every order up to n and derive smoothed estimates from the counts."""

import functools
from collections import Counter
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from grammeter.errors import NgramError
from grammeter.padding import END, pad

Ngram = Tuple[str, ...]


def checks_sentence(method: Callable) -> Callable:
    """Decorator: reject a sentence that is empty (NG-301) or holds a non-string or empty token (NG-302)."""

    @functools.wraps(method)
    def wrapper(self, sentence: Sequence[str], *args, **kwargs):
        tokens = list(sentence)
        if not tokens:
            raise NgramError("NG-301", "sentence has no tokens")
        for position, token in enumerate(tokens):
            if not isinstance(token, str) or not token:
                raise NgramError("NG-302", f"token {position} is not a non-empty string")
        return method(self, tokens, *args, **kwargs)

    return wrapper


class NgramCounter:
    """Counts every n-gram of order 1..n over padded sentences, one table per order."""

    def __init__(self, order: int = 3) -> None:
        if order < 1:
            raise NgramError("NG-101", f"model order must be at least 1, got {order}")
        self.order = order
        self._tables: List[Counter] = [Counter() for _ in range(order)]
        self._sentences = 0

    @property
    def sentences(self) -> int:
        """Number of sentences counted so far."""
        return self._sentences

    @checks_sentence
    def update(self, sentence: Sequence[str]) -> None:
        """Count one tokenized sentence; order-k n-grams see k - 1 start markers and one end marker."""
        for n in range(1, self.order + 1):
            padded = pad(sentence, n)
            table = self._tables[n - 1]
            for i in range(len(padded) - n + 1):
                table[tuple(padded[i:i + n])] += 1
        self._sentences += 1

    def update_many(self, sentences: Iterable[Sequence[str]]) -> None:
        """Count several tokenized sentences."""
        for sentence in sentences:
            self.update(sentence)

    def _checked_table(self, order: int) -> Counter:
        """Validate a request for one order and return that order's count table.

        Raises NgramError NG-201 ("order <order> is outside 1..<model order>") for an order the
        counter does not keep, and NG-202 ("no sentences counted yet") before the first update.
        """
        if not 1 <= order <= self.order:
            raise NgramError("NG-201", f"order {order} is outside 1..{self.order}")
        if not self._sentences:
            raise NgramError("NG-202", "no sentences counted yet")
        return self._tables[order - 1]

    def count(self, *gram: str) -> int:
        """Raw count of an n-gram given word by word (0 if unseen or of an order not kept)."""
        if not 1 <= len(gram) <= self.order:
            return 0
        return self._tables[len(gram) - 1][gram]

    def good_turing(self, order: int, k: int = 5) -> Tuple[Dict[Ngram, float], float]:
        """
        Computes Good-Turing adjusted counts for every n-gram of one order. Writing N(r) for the number of distinct n-grams seen exactly r times, an n-gram seen r times gets the adjusted count (r + 1) * N(r + 1) / N(r) when r is below k and N(r + 1) is not zero; otherwise it keeps its raw count. Also returns the probability mass Good-Turing reserves for unseen n-grams: N(1) divided by the total number of n-gram occurrences of that order. The counts are the ones the counter keeps for that order, sentence-boundary markers included. Asking for an order the counter does not keep, or asking before any sentence has been counted, is rejected with the project's standard validation error, code and message.

        Input-Output Arguments
        :param self: NgramCounter. The counter that keeps one count table per n-gram order.
        :param order: int. The n-gram order to smooth.
        :param k: int, optional. Counts below k are adjusted; counts of k or more are trusted as they are. Defaults to 5.
        :return: Tuple[Dict[Tuple[str, ...], float], float]. The adjusted count of every n-gram of that order, and the unseen probability mass.
        """
        table = self._checked_table(order)
        freq = Counter(table.values())
        total = sum(table.values())
        adjusted = {}
        for gram, r in table.items():
            if r < k and freq[r + 1]:
                adjusted[gram] = (r + 1) * freq[r + 1] / freq[r]
            else:
                adjusted[gram] = float(r)
        return adjusted, freq[1] / total

    def most_common(self, order: int, n: int = 10) -> List[Tuple[Ngram, int]]:
        """The n most frequent n-grams of one order, ties in first-seen order."""
        return self._checked_table(order).most_common(n)

    def vocabulary(self) -> List[str]:
        """Words seen so far, end marker excluded, in alphabetical order."""
        return sorted(gram[0] for gram in self._tables[0] if gram[0] != END)

    def prune(self, min_count: int) -> int:
        """Drop n-grams seen fewer than min_count times from every table; return how many were dropped."""
        if min_count < 1:
            raise NgramError("NG-401", f"min_count must be at least 1, got {min_count}")
        dropped = 0
        for table in self._tables:
            rare = [gram for gram, seen in table.items() if seen < min_count]
            for gram in rare:
                del table[gram]
            dropped += len(rare)
        return dropped
