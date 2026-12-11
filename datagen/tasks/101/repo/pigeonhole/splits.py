"""Deterministic train/test splitting that keeps every label on both sides."""

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

from pigeonhole.errors import SparseLabelError
from pigeonhole.labels import canonical_label

Example = Tuple[str, str]  # (text, label)

MIN_EXAMPLES_PER_LABEL = 3


def label_counts(examples: Sequence[Example]) -> Dict[str, int]:
    """Count the examples of every canonical label."""
    return dict(Counter(canonical_label(label) for _, label in examples))


def holdout_size(group_size: int, fraction: float) -> int:
    """Number of test examples for one label group.

    The fraction of the group is rounded half up, then kept between 1 and group_size - 1.
    """
    quota = math.floor(group_size * fraction + 0.5)
    return max(1, min(group_size - 1, quota))


def stratified_holdout(examples: Sequence[Example], test_fraction: float = 0.2) -> Tuple[List[Example], List[Example]]:
    """
    Splits labelled examples into a training list and a test list so that every label is represented on both sides. Labels are first normalized the same way as everywhere else in the project, and the returned examples carry the normalized label. Examples are grouped by normalized label; a label with too few examples to be split safely raises the project's sparse-label error. From each group, the number of held-out examples is derived from the test fraction the way the project sizes its holdouts, and those examples are the last ones of the group. Both returned lists keep the original order of the examples. An empty input gives two empty lists, and a test fraction that is not strictly between 0 and 1 raises a ValueError.

    Input-Output Arguments
    :param examples: Sequence[Example]. The (text, label) pairs to split; labels may use any casing, spacing or hyphenation.
    :param test_fraction: float, optional. The share of each label group to hold out for testing. Defaults to 0.2.
    :return: Tuple[List[Example], List[Example]]. The training examples and the test examples, each as (text, normalized label) pairs in input order.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be strictly between 0 and 1, got {test_fraction}")
    normalized = [(text, canonical_label(label)) for text, label in examples]
    groups: Dict[str, List[int]] = {}
    for position, (_, label) in enumerate(normalized):
        groups.setdefault(label, []).append(position)
    held_out = set()
    for label, positions in groups.items():
        if len(positions) < MIN_EXAMPLES_PER_LABEL:
            raise SparseLabelError(label, len(positions))
        quota = holdout_size(len(positions), test_fraction)
        held_out.update(positions[len(positions) - quota:])
    train = [example for i, example in enumerate(normalized) if i not in held_out]
    test = [example for i, example in enumerate(normalized) if i in held_out]
    return train, test


class HoldoutPlan:
    """Reusable split settings whose test fraction is validated on every change."""

    def __init__(self, test_fraction: float = 0.2) -> None:
        self.test_fraction = test_fraction

    @property
    def test_fraction(self) -> float:
        """Share of each label group that goes to the test side."""
        return self._test_fraction

    @test_fraction.setter
    def test_fraction(self, value: float) -> None:
        if not 0.0 < value < 1.0:
            raise ValueError(f"test_fraction must be strictly between 0 and 1, got {value}")
        self._test_fraction = float(value)

    def split(self, examples: Sequence[Example]) -> Tuple[List[Example], List[Example]]:
        """Split examples with this plan's test fraction."""
        return stratified_holdout(examples, self._test_fraction)

    def test_sizes(self, examples: Sequence[Example]) -> Dict[str, int]:
        """Number of test examples each label would contribute, without splitting."""
        return {label: holdout_size(n, self._test_fraction) for label, n in label_counts(examples).items()}
