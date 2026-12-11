"""Word n-gram model scored with stupid backoff (Brants et al., 2007)."""

from collections import Counter
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

from wordcast.corpus import read_sentences

BOS = "<s>"


class BackoffModel:
    """N-gram counts over start-padded sentences, scored with stupid backoff."""

    def __init__(self, order: int = 3, alpha: float = 0.4) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.order = order
        self._alpha = alpha
        self._ngrams: Counter = Counter()  # n-gram tuple -> count, every order 1..order
        self._contexts: Counter = Counter()  # history tuple -> times it was followed by a word
        self._total = 0  # number of real (non-padding) word tokens

    @classmethod
    def from_lines(cls, lines: Iterable[str], order: int = 3, alpha: float = 0.4) -> "BackoffModel":
        """Build and fit a model from raw text lines, one sentence per line."""
        return cls(order, alpha).fit(read_sentences(lines))

    def __len__(self) -> int:
        return sum(1 for gram in self._ngrams if len(gram) == 1)

    def __contains__(self, word: str) -> bool:
        return (word,) in self._ngrams

    def _padded(self, words: Sequence[str]) -> Iterator[str]:
        """Yield order-1 sentence-start markers followed by the words."""
        for _ in range(self.order - 1):
            yield BOS
        yield from words

    def _iter_ngrams(self, sentence: Sequence[str]) -> Iterator[Tuple[str, ...]]:
        """Yield every n-gram of orders 1..order that ends on a real word of the sentence."""
        padded = list(self._padded(sentence))
        for end in range(self.order - 1, len(padded)):
            for n in range(1, self.order + 1):
                yield tuple(padded[end - n + 1:end + 1])

    def fit(self, sentences: Iterable[Sequence[str]]) -> "BackoffModel":
        """Count n-grams and their histories from tokenized sentences; returns self."""
        for sentence in sentences:
            for gram in self._iter_ngrams(sentence):
                self._ngrams[gram] += 1
                if len(gram) > 1:
                    self._contexts[gram[:-1]] += 1
            self._total += len(sentence)
        return self

    @property
    def vocabulary(self) -> List[str]:
        """Known words, sorted."""
        return sorted(gram[0] for gram in self._ngrams if len(gram) == 1)

    def score(self, word: str, history: Sequence[str]) -> float:
        """Stupid-backoff score of word after history (the preceding words of the sentence).

        Uses the relative frequency of word after the longest padded history that
        was seen followed by it, multiplied by alpha once per order backed off;
        the last resort is the word's relative frequency. Not a probability.
        """
        padded = list(self._padded(history))
        context = tuple(padded[len(padded) - (self.order - 1):]) if self.order > 1 else ()
        penalty = 1.0
        while context:
            seen = self._ngrams[context + (word,)]
            if seen:
                return penalty * seen / self._contexts[context]
            context = context[1:]
            penalty *= self._alpha
        if not self._total:
            return 0.0
        return penalty * self._ngrams[(word,)] / self._total

    def continuations(self, history: Sequence[str]) -> Dict[str, float]:
        """Map every known word to its stupid-backoff score as the next word after history."""
        return {word: self.score(word, history) for word in self.vocabulary}

    def iter_predictions(self, words: Sequence[str], k: int = 3) -> Iterator[Tuple[int, List[str], bool]]:
        """
        Replays a sentence word by word, the way a predictive keyboard sees it being typed, and yields the model's best guesses before each word. At every position the history is the words of the sentence that come before it. All known words are ranked by the model's backoff score for that history, best first, with ties broken alphabetically, and the k best are offered. Each step yields the position, the guesses, and whether the word actually typed is among them. This is a generator: nothing is computed until it is iterated, and a k smaller than 1 raises ValueError when iteration starts.

        Input-Output Arguments
        :param self: BackoffModel. A fitted model that provides the counts and the scoring.
        :param words: Sequence[str]. The tokenized sentence to replay.
        :param k: int, optional. How many guesses to offer at each position. Defaults to 3.
        :return: Iterator[Tuple[int, List[str], bool]]. One (position, guesses, hit) triple per word of the sentence.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        history: List[str] = []
        for position, word in enumerate(words):
            scores = self.continuations(history)
            ranked = sorted(scores, key=lambda candidate: (-scores[candidate], candidate))
            guesses = ranked[:k]
            yield position, guesses, word in guesses
            history.append(word)

    def hit_rate(self, sentences: Iterable[Sequence[str]], k: int = 3) -> float:
        """Share of words that were among the model's top-k guesses (0.0 when there are no words)."""
        hits = total = 0
        for sentence in sentences:
            for _, _, hit in self.iter_predictions(sentence, k):
                hits += hit
                total += 1
        return hits / total if total else 0.0
