"""Label models: score a bag of words against every label and keep a running tally."""

import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, Iterable, Mapping, Optional

from winnow.features import bag_of_words


class LabelModel(ABC):
    """Base class for classifiers that score a bag of words against each label."""

    def __init__(self, labels: Iterable[str]) -> None:
        self.labels = list(labels)
        if not self.labels:
            raise ValueError("a model needs at least one label")
        self._tally: Counter = Counter()

    @abstractmethod
    def label_scores(self, bag: Counter) -> Dict[str, float]:
        """Return a score for every label, in declared label order; higher means more likely."""

    def predict(self, text: str) -> str:
        """
        Classifies a raw text and returns the most likely label. The text is turned into the same bag-of-words features used everywhere else in the project and scored against every label by the concrete model; the label with the highest score wins, and ties go to the label declared first. Each successful prediction is counted in the model's running tally of predicted labels. A text that yields no features at all is rejected with a ValueError and is not counted.

        Input-Output Arguments
        :param self: LabelModel. A concrete model that knows its labels, how to score them and how many times each label was predicted so far.
        :param text: str. The raw document to classify.
        :return: str. The predicted label.
        """
        bag = bag_of_words(text)
        if not bag:
            raise ValueError("the text has no usable features")
        scores = self.label_scores(bag)
        best = max(scores, key=scores.__getitem__)
        self._tally[best] += 1
        return best

    def tally(self) -> Dict[str, int]:
        """How many times each label has been predicted so far, every declared label included."""
        return {label: self._tally[label] for label in self.labels}

    def reset_tally(self) -> None:
        """Forget every prediction counted so far."""
        self._tally.clear()


class LinearModel(LabelModel):
    """Logistic-style scorer: each label has a bias plus one weight per feature."""

    def __init__(self, weights: Mapping[str, Mapping[str, float]],
                 bias: Optional[Mapping[str, float]] = None) -> None:
        super().__init__(weights)
        self._weights = {label: dict(per_feature) for label, per_feature in weights.items()}
        self._bias = {label: float((bias or {}).get(label, 0.0)) for label in self.labels}

    def label_scores(self, bag: Counter) -> Dict[str, float]:
        """Bias plus the sum of feature weight times feature count, for every label."""
        scores = {}
        for label in self.labels:
            weights = self._weights[label]
            scores[label] = self._bias[label] + sum(weights.get(f, 0.0) * n for f, n in bag.items())
        return scores

    def probabilities(self, text: str) -> Dict[str, float]:
        """Softmax of the label scores of a text; does not touch the tally."""
        scores = self.label_scores(bag_of_words(text))
        top = max(scores.values())
        exps = {label: math.exp(score - top) for label, score in scores.items()}
        total = sum(exps.values())
        return {label: value / total for label, value in exps.items()}
