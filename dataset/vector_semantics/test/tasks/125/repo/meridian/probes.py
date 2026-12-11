"""Probing word vectors: intrusion tests and the cohesion of word sets."""

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, Sequence, Tuple

from meridian.checks import check_values, check_word_set

Vector = Tuple[float, ...]


@dataclass
class VectorTable:
    """Word vectors of one fixed width, keyed by word."""

    width: int
    rows: Dict[str, Vector] = field(default_factory=dict)

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "VectorTable":
        """Build a table from 'word v1 v2 ...' lines; the first vector fixes the width."""
        table = None
        for line in lines:
            parts = line.split()
            if not parts:
                continue
            word, values = parts[0], parts[1:]
            if table is None:
                table = cls(width=len(values))
            table.add(word, values)
        if table is None:
            raise ValueError("no vectors in the input")
        return table

    def add(self, word: str, values: Iterable[float]) -> None:
        """Store (or replace) the raw vector of a word."""
        self.rows[word] = check_values(word, values, self.width)

    def __contains__(self, word: object) -> bool:
        return word in self.rows

    def __getitem__(self, word: str) -> Vector:
        return self.rows[word]

    def __iter__(self) -> Iterator[str]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    def mean(self) -> Vector:
        """Component-wise mean of every stored vector (all zeros for an empty table)."""
        if not self.rows:
            return (0.0,) * self.width
        count = len(self.rows)
        return tuple(sum(column) / count for column in zip(*self.rows.values()))

    def unit(self, word: str) -> Vector:
        """The word's vector minus the table mean, scaled to length 1.

        A vector equal to the table mean has no direction and comes back as all zeros.
        """
        centred = [value - mean for value, mean in zip(self.rows[word], self.mean())]
        norm = math.sqrt(sum(c * c for c in centred))
        if norm == 0.0:
            return (0.0,) * self.width
        return tuple(c / norm for c in centred)


@dataclass(frozen=True)
class Intrusion:
    """Outcome of an intrusion probe."""

    word: str
    fit: float
    gap: float


def find_intruder(table: VectorTable, words: Sequence[str]) -> Intrusion:
    """
    Finds the word that does not belong in a set of probe words. The set is first validated the same way as every other probe in the project, so a set that is too small, repeats a word or contains a word the table does not know raises the project's word-set error with its usual code. The fit of a word is its average similarity to every other word of the set, where the similarity of two words is the dot product of the normalised directions that the table itself assigns to them (not of the raw stored values). The intruder is the word with the lowest fit; when several words share the lowest fit, the one that comes first in `words` is chosen. The gap is how far the intruder's fit lies below the second-lowest fit, so it is zero on a tie.

    Input-Output Arguments
    :param table: VectorTable. The word vectors to probe.
    :param words: Sequence[str]. The probe words: at least three distinct words known to the table.
    :return: Intrusion. The intruder word, its fit and its gap to the next-worst word.
    """
    check_word_set(words, table)
    units = {word: table.unit(word) for word in words}
    fits = []
    for word in words:
        dots = [sum(a * b for a, b in zip(units[word], units[other])) for other in words if other != word]
        fits.append((sum(dots) / len(dots), word))
    fits.sort(key=lambda pair: pair[0])
    (lowest, intruder), (runner_up, _) = fits[0], fits[1]
    return Intrusion(word=intruder, fit=lowest, gap=runner_up - lowest)


def cohesion(table: VectorTable, words: Sequence[str]) -> float:
    """Length of the mean direction of the words: 1.0 when they all point the same way."""
    check_word_set(words, table, minimum=1)
    total = [0.0] * table.width
    for word in words:
        for i, value in enumerate(table.unit(word)):
            total[i] += value
    return math.sqrt(sum((t / len(words)) ** 2 for t in total))


def describe(result: Intrusion, precision: int = 3) -> str:
    """One-line, human-readable summary of an intrusion probe."""
    return f"{result.word} (fit {result.fit:.{precision}f}, gap {result.gap:.{precision}f})"
