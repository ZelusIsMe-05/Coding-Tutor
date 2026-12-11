"""Labeled text corpora for training and evaluating bag-of-words classifiers."""

import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Sequence, Tuple

from holdback.splitting import split_key

_WORD = re.compile(r"[a-z']+")


def tokenize(text: str) -> List[str]:
    """Lower-cased word tokens of a text; digits and punctuation are dropped."""
    return _WORD.findall(text.lower())


@dataclass
class Example:
    """One labeled text. `held_out` is True while the example is withheld as test data."""

    text: str
    label: str
    held_out: bool = False

    def features(self) -> Counter:
        """Bag-of-words counts of the example's tokens."""
        return Counter(tokenize(self.text))


class LabeledCorpus:
    """An ordered collection of labeled examples that can lend part of itself to a test split."""

    def __init__(self, pairs: Iterable[Tuple[str, str]] = ()) -> None:
        self._examples: List[Example] = []
        for text, label in pairs:
            self.add(text, label)

    def add(self, text: str, label: str) -> Example:
        """Append a labeled example (in training) and return it."""
        if not text.strip():
            raise ValueError("cannot add an empty text")
        example = Example(text, label)
        self._examples.append(example)
        return example

    def __len__(self) -> int:
        return len(self._examples)

    def training_examples(self) -> List[Example]:
        """Examples that are not currently withheld, in insertion order."""
        return [example for example in self._examples if not example.held_out]

    def label_counts(self) -> Counter:
        """How many training examples carry each label."""
        return Counter(example.label for example in self.training_examples())

    @contextmanager
    def withhold(self, count: int) -> Iterator[List[Example]]:
        """
        Context manager that temporarily sets aside `count` training examples as a test split for the duration of a `with` block. The examples are chosen deterministically in the project's stable split order, which depends only on each example's text, so the same corpus always withholds the same examples, whatever order they were added in. Only examples that are currently in training are candidates. Inside the block the chosen examples are excluded from the training view; when the block ends, even through an exception, exactly those examples return to training (examples withheld by an enclosing block stay withheld). A negative count, or one larger than the number of training examples, raises ValueError before anything changes.

        Input-Output Arguments
        :param self: LabeledCorpus. The corpus that holds the labeled examples.
        :param count: int. How many training examples to withhold.
        :return: Iterator[List[Example]]. Yields the withheld examples, in split order.
        """
        candidates = [example for example in self._examples if not example.held_out]
        if not 0 <= count <= len(candidates):
            raise ValueError(f"cannot withhold {count} of {len(candidates)} training examples")
        chosen = sorted(candidates, key=lambda example: split_key(example.text))[:count]
        for example in chosen:
            example.held_out = True
        try:
            yield chosen
        finally:
            for example in chosen:
                example.held_out = False

    def vocabulary(self) -> List[str]:
        """Sorted list of the tokens that occur in training examples."""
        words = set()
        for example in self.training_examples():
            words.update(tokenize(example.text))
        return sorted(words)

    def majority_label(self) -> str:
        """Most common label among training examples; ties go to the alphabetically first label."""
        counts = self.label_counts()
        if not counts:
            raise ValueError("the corpus has no training examples")
        return min(counts, key=lambda label: (-counts[label], label))


def accuracy(predicted: Sequence[str], gold: Sequence[str]) -> float:
    """Fraction of positions where the predicted label equals the gold label."""
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold labels differ in length")
    if not gold:
        return 0.0
    return sum(p == g for p, g in zip(predicted, gold)) / len(gold)


def majority_baseline(corpus: LabeledCorpus, test_size: int) -> float:
    """Accuracy of always predicting the training majority label on a withheld test split."""
    with corpus.withhold(test_size) as test:
        guess = corpus.majority_label()
        return accuracy([guess] * len(test), [example.label for example in test])
