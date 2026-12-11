"""Character n-gram profiles compared by rank-order statistics (Cavnar & Trenkle style)."""

from collections import Counter
from typing import Dict, Iterable, List, Tuple

PAD = "_"


class CharProfile:
    """Counts the character n-grams of text samples and ranks the most frequent ones."""

    class EmptyProfile(ValueError):
        """Raised when two profiles are compared and one of them has not counted any n-gram."""

    def __init__(self, n: int = 3, size: int = 300) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        self._n = n
        self._counts: Counter = Counter()
        self.size = size

    @classmethod
    def from_texts(cls, texts: Iterable[str], n: int = 3, size: int = 300) -> "CharProfile":
        """Build a profile and feed it every text in turn."""
        profile = cls(n=n, size=size)
        for text in texts:
            profile.feed(text)
        return profile

    @property
    def n(self) -> int:
        """Length of the counted character n-grams; fixed at construction."""
        return self._n

    @property
    def size(self) -> int:
        """How many of the most frequent n-grams take part in the ranking."""
        return self._size

    @size.setter
    def size(self, value: int) -> None:
        if value < 1:
            raise ValueError("size must be at least 1")
        self._size = int(value)

    @property
    def ranked(self) -> List[str]:
        """The n-grams by descending count, ties in alphabetical order, cut to the current size."""
        order = sorted(self._counts.items(), key=lambda item: (-item[1], item[0]))
        return [gram for gram, _ in order[:self._size]]

    def feed(self, text: str) -> "CharProfile":
        """Count the n-grams of every lower-cased word of text, keeping letters only and
        padding each word with one PAD on both sides; returns self."""
        for raw in text.lower().split():
            word = "".join(ch for ch in raw if ch.isalpha())
            if not word:
                continue
            padded = f"{PAD}{word}{PAD}"
            for i in range(len(padded) - self._n + 1):
                self._counts[padded[i:i + self._n]] += 1
        return self

    def count(self, gram: str) -> int:
        """How many times the n-gram was seen, 0 if never."""
        return self._counts[gram]

    def __len__(self) -> int:
        return len(self._counts)

    def out_of_place(self, other: "CharProfile") -> int:
        """
        Measures how far a document's profile is from this reference profile with the out-of-place rank statistic. Both profiles take part through their rankings of most frequent n-grams, as limited by their current sizes. For every n-gram in the document's ranking, the distance grows by the absolute difference between its position there and its position in this profile's ranking; an n-gram that this profile's ranking does not contain costs as much as the length of this profile's ranking. The measure is therefore not symmetric. If either profile has not counted any n-gram yet, the profile class's own error for empty profiles is raised instead of returning a distance.

        Input-Output Arguments
        :param self: CharProfile. The reference profile, for example one built from a sample of a language.
        :param other: CharProfile. The profile of the document being identified.
        :return: int. The sum of the rank displacements and penalties; 0 when both rankings are identical.
        """
        mine = self.ranked
        theirs = other.ranked
        if not mine or not theirs:
            raise self.EmptyProfile("cannot compare a profile that has no n-grams")
        position = {gram: rank for rank, gram in enumerate(mine)}
        penalty = len(mine)
        total = 0
        for rank, gram in enumerate(theirs):
            if gram in position:
                total += abs(position[gram] - rank)
            else:
                total += penalty
        return total

    def scores(self, references: Dict[str, "CharProfile"]) -> List[Tuple[str, int]]:
        """Distance from every reference profile to this document profile, nearest first,
        ties by name."""
        pairs = [(name, profile.out_of_place(self)) for name, profile in references.items()]
        return sorted(pairs, key=lambda pair: (pair[1], pair[0]))

    def closest(self, references: Dict[str, "CharProfile"]) -> str:
        """Name of the reference profile nearest to this document profile."""
        if not references:
            raise ValueError("no reference profiles given")
        return self.scores(references)[0][0]
