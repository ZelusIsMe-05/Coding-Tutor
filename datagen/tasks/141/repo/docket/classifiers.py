"""Bag-of-words text classifiers that share one coded label scheme."""

import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Set, Union

LabelKey = Union[str, int]


class UnknownLabel(KeyError):
    """Raised when a label name, alias or code is not part of a classifier's scheme."""


def bag_of_words(text: str) -> Counter:
    """Count lower-cased whitespace tokens after stripping punctuation from their edges."""
    tokens = (token.strip(".,;:!?\"'()[]").lower() for token in text.split())
    return Counter(token for token in tokens if token)


class TextClassifier(ABC):
    """Abstract base for classifiers scoring a text against every label; a label's code is its position in `labels`."""

    def __init__(self, labels: Sequence[str], aliases: Optional[Mapping[str, str]] = None) -> None:
        folded = [label.casefold() for label in labels]
        if not folded or len(set(folded)) != len(folded):
            raise ValueError("labels must be non-empty and unique ignoring case")
        self._labels: List[str] = list(labels)
        self._registry: Dict[str, int] = {name: code for code, name in enumerate(folded)}
        for alias, label in (aliases or {}).items():
            self._registry[alias.casefold()] = self.lookup(label)

    def lookup(self, key: LabelKey) -> int:
        """Resolve a label name or alias (case-insensitive) or an in-range integer code; else raise UnknownLabel."""
        if isinstance(key, int) and not isinstance(key, bool):
            if 0 <= key < len(self._labels):
                return key
            raise UnknownLabel(key)
        code = self._registry.get(str(key).casefold())
        if code is None:
            raise UnknownLabel(key)
        return code

    @abstractmethod
    def fit(self, texts: Sequence[str], gold: Sequence[LabelKey]) -> "TextClassifier":
        """Estimate the model from labelled texts and return the classifier itself."""

    @abstractmethod
    def decision_scores(self, text: str) -> List[float]:
        """Return one score per label code for the text; a higher score means a more likely label."""

    def confusion_grid(self, texts: Sequence[str], gold: Sequence[LabelKey],
                       skip_unknown: bool = False) -> List[List[int]]:
        """
        Classifies every text and cross-tabulates the predictions against the gold labels. The result is a square grid with one row and one column per label of the classifier's scheme, in code order: the cell at row i and column j counts the texts whose gold label has code i and whose predicted label has code j. A text is predicted as the label that the classifier scores highest, and a tie goes to the label with the smaller code. Gold labels may be given as label names, aliases or integer codes and are resolved the same way as everywhere else in the classifier. A gold label that cannot be resolved raises the classifier's unknown-label error, unless skip_unknown is true, in which case that text is left out. Raises ValueError if texts and gold differ in length.

        Input-Output Arguments
        :param self: TextClassifier. A fitted classifier that defines the label scheme and scores texts.
        :param texts: Sequence[str]. The texts to classify.
        :param gold: Sequence[Union[str, int]]. The gold label of each text, written as a name, an alias or a code.
        :param skip_unknown: bool, optional. Whether to leave out texts whose gold label is unknown instead of raising. Defaults to False.
        :return: List[List[int]]. The confusion counts, rows indexed by gold code and columns by predicted code. Every cell is zero when no text is counted.
        """
        if len(texts) != len(gold):
            raise ValueError("texts and gold must have the same length")
        size = len(self._labels)
        grid = [[0] * size for _ in range(size)]
        for text, key in zip(texts, gold):
            try:
                actual = self.lookup(key)
            except KeyError:
                if skip_unknown:
                    continue
                raise
            scores = self.decision_scores(text)
            predicted = scores.index(max(scores))
            grid[actual][predicted] += 1
        return grid


class MultinomialNB(TextClassifier):
    """Multinomial Naive Bayes over bags of words with add-alpha smoothing."""

    def __init__(self, labels: Sequence[str], aliases: Optional[Mapping[str, str]] = None,
                 alpha: float = 1.0) -> None:
        super().__init__(labels, aliases)
        self.alpha = alpha
        self._doc_counts = [0] * len(self._labels)
        self._word_counts: List[Counter] = [Counter() for _ in self._labels]
        self._vocab: Set[str] = set()

    def fit(self, texts: Sequence[str], gold: Sequence[LabelKey]) -> "MultinomialNB":
        for text, key in zip(texts, gold, strict=True):
            code, bag = self.lookup(key), bag_of_words(text)
            self._doc_counts[code] += 1
            self._word_counts[code].update(bag)
            self._vocab.update(bag)
        return self

    def decision_scores(self, text: str) -> List[float]:
        total = sum(self._doc_counts)
        if total == 0:
            raise RuntimeError("the classifier has not been fitted")
        bag = bag_of_words(text)
        scores = []
        for code, counts in enumerate(self._word_counts):
            score = math.log((self._doc_counts[code] + self.alpha) / (total + self.alpha * len(self._labels)))
            denominator = sum(counts.values()) + self.alpha * len(self._vocab)
            for word, n in bag.items():
                if word in self._vocab:
                    score += n * math.log((counts[word] + self.alpha) / denominator)
            scores.append(score)
        return scores


class LogisticScorer(TextClassifier):
    """One-vs-rest logistic scorer: a sigmoid of per-label word weights plus a bias."""

    def __init__(self, labels: Sequence[str], aliases: Optional[Mapping[str, str]] = None,
                 weights: Optional[Mapping[LabelKey, Mapping[str, float]]] = None,
                 rate: float = 0.1, epochs: int = 20) -> None:
        super().__init__(labels, aliases)
        self.rate, self.epochs = rate, epochs
        self._weights: List[Dict[str, float]] = [{} for _ in self._labels]
        self._bias = [0.0] * len(self._labels)
        for key, table in (weights or {}).items():
            self._weights[self.lookup(key)].update(table)

    def _probabilities(self, bag: Counter) -> List[float]:
        """Sigmoid of each label's weighted word sum plus its bias."""
        return [1.0 / (1.0 + math.exp(-(bias + sum(table.get(w, 0.0) * n for w, n in bag.items()))))
                for table, bias in zip(self._weights, self._bias)]

    def fit(self, texts: Sequence[str], gold: Sequence[LabelKey]) -> "LogisticScorer":
        examples = [(bag_of_words(text), self.lookup(key)) for text, key in zip(texts, gold, strict=True)]
        for _ in range(self.epochs):
            for bag, code in examples:
                for label, prob in enumerate(self._probabilities(bag)):
                    step = self.rate * ((1.0 if label == code else 0.0) - prob)
                    self._bias[label] += step
                    for word, n in bag.items():
                        self._weights[label][word] = self._weights[label].get(word, 0.0) + step * n
        return self

    def decision_scores(self, text: str) -> List[float]:
        return self._probabilities(bag_of_words(text))
