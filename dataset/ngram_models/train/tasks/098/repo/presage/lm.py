"""Language-model interface, a smoothed bigram model and n-best rescoring."""

import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple

BOS = "<s>"
EOS = "</s>"


class LanguageModel(ABC):
    """Interface shared by presage models: subclasses supply per-word log-probabilities."""

    order: int = 2

    @abstractmethod
    def logprob(self, word: str, context: Tuple[str, ...]) -> float:
        """Natural-log probability of word after the (order - 1) preceding words."""

    def sentence_logprob(self, tokens: Sequence[str]) -> float:
        """Log-probability of a whole sentence: the start is padded with order - 1 BOS
        markers and the EOS marker after the last token is scored as well."""
        padded = [BOS] * (self.order - 1) + list(tokens) + [EOS]
        total = 0.0
        for i in range(self.order - 1, len(padded)):
            total += self.logprob(padded[i], tuple(padded[i - self.order + 1:i]))
        return total


class AddKBigram(LanguageModel):
    """Bigram model with add-k smoothing; the vocabulary is the training words plus EOS."""

    order = 2

    def __init__(self, sentences: Iterable[Sequence[str]], k: float = 0.5) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self._pairs: Counter = Counter()
        self._history: Counter = Counter()
        vocab = {EOS}
        for sentence in sentences:
            padded = [BOS, *sentence, EOS]
            vocab.update(sentence)
            for prev, word in zip(padded, padded[1:]):
                self._pairs[prev, word] += 1
                self._history[prev] += 1
        self.vocab_size = len(vocab)

    def logprob(self, word: str, context: Tuple[str, ...]) -> float:
        prev = context[-1] if context else BOS
        numerator = self._pairs[prev, word] + self.k
        denominator = self._history[prev] + self.k * self.vocab_size
        return math.log(numerator / denominator)


def length_penalty(length: int, alpha: float = 0.6) -> float:
    """GNMT-style length normaliser ((5 + length) / 6) ** alpha; log-probabilities are divided by it."""
    return ((5 + length) / 6) ** alpha


def rescore_hypotheses(
    model: LanguageModel, hypotheses: Iterable[str], top: Optional[int] = None
) -> List[Tuple[str, float]]:
    """
    Re-ranks an n-best list of candidate sentences with a language model. Each hypothesis is a string of whitespace-separated tokens. Its score is the model's log-probability of the whole sentence, counted from the sentence start up to and including the end of the sentence, divided by the project's length penalty for the number of tokens in the hypothesis. The result pairs every hypothesis (as given) with its score, best score first; hypotheses with equal scores keep their input order. Raises ValueError when top is smaller than 1 or when a hypothesis contains no token.

    Input-Output Arguments
    :param model: LanguageModel. Any presage language model.
    :param hypotheses: Iterable[str]. The candidate sentences, for example from a speech recognizer.
    :param top: Optional[int], optional. Keep only this many best pairs; None keeps them all. Defaults to None.
    :return: List[Tuple[str, float]]. (hypothesis, score) pairs from best to worst.
    """
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    scored: List[Tuple[str, float]] = []
    for hypothesis in hypotheses:
        tokens = hypothesis.split()
        if not tokens:
            raise ValueError("a hypothesis must contain at least one token")
        total = model.sentence_logprob(tokens)
        scored.append((hypothesis, total / length_penalty(len(tokens))))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored if top is None else scored[:top]


def best_hypothesis(model: LanguageModel, hypotheses: Iterable[str]) -> str:
    """The hypothesis the model prefers once scores are length-normalised."""
    return rescore_hypotheses(model, hypotheses, top=1)[0][0]
