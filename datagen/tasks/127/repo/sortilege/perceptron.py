"""A multi-class perceptron over bag-of-words features."""

from collections import Counter
from typing import Dict, Iterable, List, Mapping, NamedTuple, Sequence, Tuple

from sortilege.features import featurize


class Example(NamedTuple):
    """One labelled training text."""

    text: str
    label: str


class EpochReport(NamedTuple):
    """Summary of one pass over the training data."""

    epoch: int
    seen: int
    mistakes: int

    @property
    def accuracy(self) -> float:
        return 1.0 - self.mistakes / self.seen if self.seen else 0.0


class Perceptron:
    """Multi-class perceptron with one sparse weight vector per label."""

    def __init__(self, labels: Sequence[str]) -> None:
        if len(labels) < 2 or len(set(labels)) != len(labels):
            raise ValueError("a perceptron needs at least two distinct labels")
        self.labels = tuple(labels)
        self.weights: Dict[str, Counter] = {label: Counter() for label in self.labels}
        self.history: List[EpochReport] = []
        self.updates = 0
        self._epoch_seen = 0
        self._epoch_mistakes = 0

    def scores(self, features: Mapping[str, int]) -> Dict[str, float]:
        """Dot product of the features with the weights of each label."""
        return {
            label: sum(weights[name] * value for name, value in features.items())
            for label, weights in self.weights.items()
        }

    def predict(self, features: Mapping[str, int]) -> str:
        """Highest-scoring label; ties go to the label listed first."""
        scores = self.scores(features)
        return max(self.labels, key=scores.__getitem__)

    def learn(self, features: Mapping[str, int], gold: str) -> str:
        """Predict a label; on a mistake, move the weights toward `gold` and away from the guess.

        Each call counts the example toward the open epoch; each mistake also adds one to `updates`.
        """
        if gold not in self.weights:
            raise KeyError(f"unknown label {gold!r}")
        guess = self.predict(features)
        self._epoch_seen += 1
        if guess != gold:
            for name, value in features.items():
                self.weights[gold][name] += value
                self.weights[guess][name] -= value
            self.updates += 1
            self._epoch_mistakes += 1
        return guess

    def close_epoch(self) -> EpochReport:
        """Append a report of the examples learned since the last call to `history`, numbered after
        the reports already there, then reset the epoch counters and return the report."""
        report = EpochReport(len(self.history) + 1, self._epoch_seen, self._epoch_mistakes)
        self.history.append(report)
        self._epoch_seen = self._epoch_mistakes = 0
        return report


def run_epochs(model: Perceptron, examples: Iterable[Tuple[str, str]], max_epochs: int = 10) -> List[EpochReport]:
    """
    Trains the perceptron with repeated passes over labelled texts, always in the given order, until a pass makes no mistake or `max_epochs` passes have been made. Each text is turned into the project's standard bag-of-words features once, before training starts; a text that yields no feature at all is skipped and never counts as seen. In every pass each remaining example is learned exactly once by the model, which updates its weights when it guesses wrong. Every pass is recorded as one new epoch in the model's training history, numbered after the epochs already there, and the model's running update count grows by one per mistake. A `max_epochs` below 1, or examples none of which has any feature, raise ValueError before the model is touched.

    Input-Output Arguments
    :param model: Perceptron. The model to train; its weights, update count and history change.
    :param examples: Iterable[Tuple[str, str]]. The (text, label) pairs, for example Example tuples.
    :param max_epochs: int, optional. The largest number of passes to make. Defaults to 10.
    :return: List[EpochReport]. The reports of the passes made by this call, oldest first; they are also the newest entries of the model's history.
    """
    if max_epochs < 1:
        raise ValueError("max_epochs must be at least 1")
    prepared = []
    for text, label in examples:
        features = featurize(text)
        if features:
            prepared.append((features, label))
    if not prepared:
        raise ValueError("no example has any feature")
    reports = []
    for _ in range(max_epochs):
        clean = True
        for features, label in prepared:
            if model.learn(features, label) != label:
                clean = False
        reports.append(model.close_epoch())
        if clean:
            break
    return reports


def error_rate(model: Perceptron, examples: Iterable[Tuple[str, str]]) -> float:
    """Share of examples the model labels wrongly, without learning from them."""
    total = wrong = 0
    for text, label in examples:
        total += 1
        wrong += model.predict(featurize(text)) != label
    return wrong / total if total else 0.0


def top_features(model: Perceptron, label: str, n: int = 5) -> List[Tuple[str, int]]:
    """The n features with the largest positive weight for a label, heaviest first."""
    weights = model.weights[label]
    ranked = sorted((item for item in weights.items() if item[1] > 0), key=lambda item: (-item[1], item[0]))
    return ranked[:n]
