"""Counting n-grams over tokenized sentences and generating text from the counts."""

import math
from collections import Counter
from typing import Dict, Iterable, Iterator, List, Sequence, Set, Tuple

from babbler.smoothing import resolve_smoother

START = "<BOS>"
END = "<EOS>"


def pad(sentence: Sequence[str], order: int) -> List[str]:
    """Add order-1 start markers before a sentence and one end marker after it."""
    return [START] * (order - 1) + list(sentence) + [END]


class NgramTable:
    """Counts of the words seen after each context of order-1 tokens."""

    def __init__(self, order: int = 2) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self._counts: Dict[Tuple[str, ...], Counter] = {}
        self.vocabulary: Set[str] = set()

    @classmethod
    def from_sentences(cls, sentences: Iterable[Sequence[str]], order: int = 2) -> "NgramTable":
        """Build a table from tokenized sentences."""
        table = cls(order)
        for sentence in sentences:
            table.add_sentence(sentence)
        return table

    def add_sentence(self, sentence: Sequence[str]) -> None:
        """Count the n-grams of one padded sentence; the end marker joins the vocabulary, the start marker does not."""
        tokens = pad(sentence, self.order)
        for i in range(self.order - 1, len(tokens)):
            context = tuple(tokens[i - self.order + 1:i])
            self._counts.setdefault(context, Counter())[tokens[i]] += 1
            self.vocabulary.add(tokens[i])

    def context_of(self, history: Sequence[str]) -> Tuple[str, ...]:
        """The last order-1 tokens of a history, left-padded with start markers."""
        if self.order == 1:
            return ()
        padded = [START] * (self.order - 1) + list(history)
        return tuple(padded[-(self.order - 1):])

    def continuations(self, history: Sequence[str]) -> Counter:
        """Counter of the words seen after the context of `history`; empty if never seen."""
        return Counter(self._counts.get(self.context_of(history), {}))


def sentence_logprob(table: NgramTable, sentence: Sequence[str], smoothing: str = "laplace") -> float:
    """Natural-log probability of a sentence plus its end marker; -inf if a word gets probability 0."""
    smoother = resolve_smoother(smoothing)
    history: List[str] = []
    total = 0.0
    for word in list(sentence) + [END]:
        prob = smoother(table, history, word)
        if prob <= 0.0:
            return float("-inf")
        total += math.log(prob)
        history.append(word)
    return total


def greedy_continuation(
    table: NgramTable,
    prompt: Sequence[str],
    smoothing: str = "mle",
    limit: int = 10,
) -> Iterator[Tuple[str, float]]:
    """
    Lazily continues a prompt by repeatedly choosing the most probable next word, and yields each chosen word with its probability. Probabilities come from the smoothing method named by `smoothing`, which is resolved the same way as smoothing names everywhere else in the project, so an unknown name raises the project's lookup error as soon as iteration starts. At each step the candidates are the words the table has seen after the current context (the prompt followed by the words generated so far, padded at the start like a sentence); the candidate with the highest smoothed probability wins, ties going to the alphabetically first word. Generation stops when the current context was never seen, when the end-of-sentence marker wins (the marker itself is not yielded), or after `limit` words.

    Input-Output Arguments
    :param table: NgramTable. The n-gram counts to generate from.
    :param prompt: Sequence[str]. Tokens that the generated words continue; may be empty to start a sentence.
    :param smoothing: str, optional. Name of the smoothing method used for the probabilities. Defaults to "mle".
    :param limit: int, optional. Maximum number of words to yield. Defaults to 10.
    :return: Iterator[Tuple[str, float]]. (word, smoothed probability) pairs in generation order.
    """
    smoother = resolve_smoother(smoothing)
    history = list(prompt)
    for _ in range(limit):
        candidates = table.continuations(history)
        if not candidates:
            return
        scored = {word: smoother(table, history, word) for word in candidates}
        best = min(scored, key=lambda word: (-scored[word], word))
        if best == END:
            return
        yield best, scored[best]
        history.append(best)


def perplexity(table: NgramTable, sentences: Iterable[Sequence[str]],
               smoothing: str = "laplace") -> float:
    """Per-token perplexity of the sentences, counting each end marker as a token."""
    log_total, tokens = 0.0, 0
    for sentence in sentences:
        logprob = sentence_logprob(table, sentence, smoothing)
        if logprob == float("-inf"):
            return float("inf")
        log_total += logprob
        tokens += len(sentence) + 1
    if tokens == 0:
        raise ValueError("no tokens to score")
    return math.exp(-log_total / tokens)


def most_likely_sentence(table: NgramTable, smoothing: str = "mle", limit: int = 20) -> List[str]:
    """The words of the greedy sentence generated from an empty prompt."""
    return [word for word, _ in greedy_continuation(table, [], smoothing, limit)]
