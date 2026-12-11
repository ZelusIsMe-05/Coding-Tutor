"""Multinomial Naive Bayes with add-alpha smoothing and built-in evaluation."""

import functools
import math
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Sequence, Tuple, TypeVar

from posterior.features import bag_of_words

Method = TypeVar("Method", bound=Callable)


class InputRejected(ValueError):
    """Bad input for a classifier; `code` is a stable reason such as "NB-LENGTH"."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def check_pairs(texts: Sequence[str], labels: Sequence[str]) -> None:
    """Raise InputRejected "NB-EMPTY" when there are no texts, "NB-LENGTH" when texts and labels differ in length."""
    if not texts:
        raise InputRejected("NB-EMPTY", "no texts given")
    if len(texts) != len(labels):
        raise InputRejected("NB-LENGTH", f"{len(texts)} texts but {len(labels)} labels")


def check_gold(texts: Sequence[str], gold: Sequence[str], known: Sequence[str]) -> None:
    """Validate an evaluation set: the check_pairs codes first, then "NB-LABEL" for a gold label not in `known`."""
    check_pairs(texts, gold)
    for label in gold:
        if label not in known:
            raise InputRejected("NB-LABEL", f"gold label {label!r} was never seen in training")


def requires_fit(method: Method) -> Method:
    """Method decorator: calling the method on an unfitted model raises InputRejected "NB-UNFIT"."""

    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        if not self._labels:
            raise InputRejected("NB-UNFIT", f"{method.__name__}() needs a fitted model")
        return method(self, *args, **kwargs)

    return guarded  # type: ignore[return-value]


class NaiveBayes:
    """Multinomial Naive Bayes over bag-of-words counts with add-alpha smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self._alpha = alpha
        self._labels: List[str] = []
        self._doc_counts: Counter = Counter()
        self._word_counts: Dict[str, Counter] = defaultdict(Counter)
        self._vocab: set = set()

    @classmethod
    def from_pairs(cls, pairs: Iterable[Tuple[str, str]], alpha: float = 1.0) -> "NaiveBayes":
        """Fit a new model on (text, label) pairs."""
        pairs = list(pairs)
        return cls(alpha).fit([text for text, _ in pairs], [label for _, label in pairs])

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "NaiveBayes":
        """Count documents and words per label, replacing any earlier training."""
        check_pairs(texts, labels)
        self._doc_counts = Counter(labels)
        self._word_counts = defaultdict(Counter)
        for text, label in zip(texts, labels):
            self._word_counts[label].update(bag_of_words(text))
        self._vocab = {word for counts in self._word_counts.values() for word in counts}
        self._labels = sorted(self._doc_counts)
        return self

    @property
    def vocabulary_size(self) -> int:
        """Number of distinct words seen in training."""
        return len(self._vocab)

    def _log_joint(self, label: str, words: Counter) -> float:
        """Log prior of the label plus the smoothed log likelihood of the words; unseen words are skipped."""
        score = math.log(self._doc_counts[label] / sum(self._doc_counts.values()))
        counts = self._word_counts[label]
        denominator = sum(counts.values()) + self._alpha * len(self._vocab)
        for word, n in words.items():
            if word in self._vocab:
                score += n * math.log((counts[word] + self._alpha) / denominator)
        return score

    @requires_fit
    def best_label(self, text: str) -> str:
        """The most probable label for a text; ties go to the alphabetically first label."""
        words = bag_of_words(text)
        return max(self._labels, key=lambda label: self._log_joint(label, words))

    @requires_fit
    def evaluate(self, texts: Sequence[str], gold: Sequence[str]) -> Dict[str, float]:
        """
        Evaluates the classifier on a labelled set. Each text is classified the way the model normally picks a single label, and the predictions are compared with the gold labels to compute accuracy and macro-averaged precision, recall and F1. The macro averages run over every label the model was trained on, including labels that appear in neither the gold labels nor the predictions; a label that was never predicted has precision 0.0, a label with no gold examples has recall 0.0, and F1 is 0.0 when precision and recall are both zero. The evaluation set is validated the same way as everywhere else in the project, so an empty set, a length mismatch or a gold label the model never saw is rejected with the project's input error and its matching code.

        Input-Output Arguments
        :param self: NaiveBayes. A fitted classifier.
        :param texts: Sequence[str]. The texts to classify.
        :param gold: Sequence[str]. The correct label of each text, in the same order.
        :return: Dict[str, float]. The keys "accuracy", "macro_precision", "macro_recall" and "macro_f1".
        """
        check_gold(texts, gold, self._labels)
        predicted = [self.best_label(text) for text in texts]
        tp, fp, fn = Counter(), Counter(), Counter()
        for truth, guess in zip(gold, predicted):
            if truth == guess:
                tp[truth] += 1
            else:
                fp[guess] += 1
                fn[truth] += 1
        sums = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        for label in self._labels:
            predicted_n = tp[label] + fp[label]
            gold_n = tp[label] + fn[label]
            precision = tp[label] / predicted_n if predicted_n else 0.0
            recall = tp[label] / gold_n if gold_n else 0.0
            sums["precision"] += precision
            sums["recall"] += recall
            sums["f1"] += 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        n_labels = len(self._labels)
        return {
            "accuracy": sum(tp.values()) / len(gold),
            "macro_precision": sums["precision"] / n_labels,
            "macro_recall": sums["recall"] / n_labels,
            "macro_f1": sums["f1"] / n_labels,
        }

    @requires_fit
    def confusion(self, texts: Sequence[str], gold: Sequence[str]) -> Dict[Tuple[str, str], int]:
        """Count (gold, predicted) label pairs over a validated evaluation set."""
        check_gold(texts, gold, self._labels)
        return dict(Counter(zip(gold, (self.best_label(text) for text in texts))))

    def __repr__(self) -> str:
        return f"NaiveBayes(alpha={self._alpha}, labels={self._labels})"
