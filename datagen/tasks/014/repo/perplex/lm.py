"""Count-based n-gram language model with add-k smoothing.

Sentences are padded with boundary markers before counting. Markers are written
in angle brackets so they can never clash with a real word.
"""

import math
import re
from collections import Counter
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

BOS = "<s>"
EOS = "</s>"

Ngram = Tuple[str, ...]

_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\d+(?:[.,]\d+)*")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_COUNT_LINE_RE = re.compile(r"(\S+(?: \S+)*)\t([1-9]\d*)")


class EmptyVocabularyError(ValueError):
    """Raised when vocabulary pruning would remove every word of the model except the markers."""

    def __init__(self, min_count: int, vocabulary_size: int) -> None:
        super().__init__(f"min_count={min_count} would prune all {vocabulary_size} words of the vocabulary")
        self.min_count = min_count
        self.vocabulary_size = vocabulary_size


def sentences_from_text(text: str) -> List[List[str]]:
    """Split raw text into sentences after '.', '!' or '?' (or at blank lines), and each into lower-cased words."""
    sentences = []
    for chunk in _SENTENCE_BREAK_RE.split(text):
        words = [word.lower() for word in _WORD_RE.findall(chunk)]
        if words:
            sentences.append(words)
    return sentences


def ngrams(tokens: Sequence[str], n: int) -> Iterator[Ngram]:
    """All n-grams of a token sequence, left to right."""
    for i in range(len(tokens) - n + 1):
        yield tuple(tokens[i:i + n])


class NgramModel:
    """An add-k smoothed n-gram model.

    Counts of every order from 1 to the model order live in one Counter keyed by
    word tuples; the start marker is never counted as a predicted word.
    """

    def __init__(self, order: int = 2, k: float = 1.0) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        if k < 0:
            raise ValueError("k must not be negative")
        self._order = order
        self._k = k
        self._counts: Counter = Counter()

    @classmethod
    def from_text(cls, text: str, order: int = 2, k: float = 1.0) -> "NgramModel":
        """Build a model from raw text, split into sentences and words by the module's rules."""
        model = cls(order, k)
        model.update(sentences_from_text(text))
        return model

    @property
    def order(self) -> int:
        return self._order

    def update(self, sentences: Iterable[Sequence[str]]) -> None:
        """Count the n-grams of every order in tokenized sentences padded with BOS and EOS markers."""
        for sentence in sentences:
            padded = [BOS] * (self._order - 1) + list(sentence) + [EOS]
            for n in range(1, self._order + 1):
                for gram in ngrams(padded, n):
                    if gram[-1] != BOS:
                        self._counts[gram] += 1

    def count(self, *words: str) -> int:
        """How often the given word sequence was counted (0 if never)."""
        return self._counts[tuple(words)]

    def vocabulary(self) -> List[str]:
        """Every word with a unigram count, markers included, sorted."""
        return sorted(gram[0] for gram in self._counts if len(gram) == 1)

    def _context(self, history: Sequence[str]) -> Ngram:
        """The last order-1 words of the history, left-padded with start markers."""
        width = self._order - 1
        padded = (BOS,) * width + tuple(history)
        return padded[len(padded) - width:]

    def _context_total(self, context: Ngram) -> int:
        """How many counted n-grams continue the given context."""
        size = len(context) + 1
        return sum(c for gram, c in self._counts.items() if len(gram) == size and gram[:-1] == context)

    def prob(self, word: str, history: Sequence[str] = ()) -> float:
        """Add-k smoothed probability of the word after the history."""
        vocab_size = len(self.vocabulary())
        if vocab_size == 0:
            raise ValueError("the model has not been trained")
        context = self._context(history)
        denominator = self._context_total(context) + self._k * vocab_size
        if denominator == 0:
            return 0.0
        return (self._counts[context + (word,)] + self._k) / denominator

    def perplexity(self, sentences: Iterable[Sequence[str]]) -> float:
        """Per-token perplexity of tokenized sentences, the end marker of each sentence included."""
        log_total, events = 0.0, 0
        for sentence in sentences:
            history: List[str] = []
            for word in list(sentence) + [EOS]:
                p = self.prob(word, history)
                if p == 0.0:
                    return math.inf
                log_total += math.log2(p)
                events += 1
                history.append(word)
        if events == 0:
            raise ValueError("no sentences to score")
        return 2 ** (-log_total / events)

    def prune_vocabulary(self, min_count: int, keep: Optional[str] = None) -> List[str]:
        """
        Removes rare words from the model. Every word counted fewer than min_count times on its own is pruned, unless it matches the optional keep pattern in full or is a marker written in angle brackets, such as the sentence-end marker. Every stored n-gram, of any order, that contains a pruned word is deleted, so afterwards the model treats pruned words as unseen. Returns the pruned words in sorted order; the list is empty when no word is rare. ValueError is raised when min_count is smaller than 1. When every word other than the markers would be pruned, the model's own empty-vocabulary error is raised instead and the model is left unchanged.

        Input-Output Arguments
        :param self: NgramModel. The trained model whose counts are pruned in place.
        :param min_count: int. The smallest count a word needs to stay in the vocabulary.
        :param keep: str, optional. A regular expression; words that match it in full are never pruned. Defaults to None.
        :return: List[str]. The pruned words, sorted.
        """
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        protected = re.compile(keep) if keep is not None else None
        words = {
            gram[0]: count
            for gram, count in self._counts.items()
            if len(gram) == 1 and not re.fullmatch(r"<[^<>]+>", gram[0])
        }
        pruned = sorted(
            word for word, count in words.items()
            if count < min_count and not (protected and protected.fullmatch(word))
        )
        if words and len(pruned) == len(words):
            raise EmptyVocabularyError(min_count, len(words))
        doomed = set(pruned)
        for gram in [gram for gram in self._counts if doomed.intersection(gram)]:
            del self._counts[gram]
        return pruned

    def to_lines(self) -> List[str]:
        """Export the counts as 'w1 w2<TAB>count' lines, shorter n-grams first, then alphabetically."""
        ordered = sorted(self._counts.items(), key=lambda item: (len(item[0]), item[0]))
        return [f"{' '.join(gram)}\t{count}" for gram, count in ordered]

    @classmethod
    def from_lines(cls, lines: Iterable[str], order: int = 2, k: float = 1.0) -> "NgramModel":
        """Rebuild a model from lines written by to_lines; ValueError names the first bad line."""
        model = cls(order, k)
        for number, line in enumerate(lines, 1):
            match = _COUNT_LINE_RE.fullmatch(line.rstrip("\n"))
            if not match:
                raise ValueError(f"line {number}: expected 'words<TAB>count', got {line!r}")
            gram = tuple(match.group(1).split(" "))
            if len(gram) > order:
                raise ValueError(f"line {number}: {len(gram)}-gram in an order-{order} model")
            model._counts[gram] += int(match.group(2))
        return model
