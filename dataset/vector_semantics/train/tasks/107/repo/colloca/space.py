"""Sparse PPMI word vectors built from pre-counted word-context pairs."""

import math
from collections import Counter
from os import PathLike
from typing import Dict, Iterator, List, Mapping, Tuple, Union


class PPMISpace:
    """Sparse word vectors weighted by positive pointwise mutual information, in bits."""

    # Pairs seen fewer times than this are discarded: PMI wildly overrates rare events.
    MIN_PAIR_COUNT = 3

    def __init__(self, rows: Mapping[str, Mapping[str, float]]) -> None:
        self._rows: Dict[str, Dict[str, float]] = {w: dict(r) for w, r in rows.items() if r}
        self._norms: Dict[str, float] = {
            w: math.sqrt(sum(v * v for v in r.values())) for w, r in self._rows.items()
        }

    @classmethod
    def from_count_file(cls, path: Union[str, PathLike]) -> "PPMISpace":
        """
        Builds a space from a UTF-8 text file of pre-counted co-occurrences, one "word<TAB>context<TAB>count" line per entry, where count is a positive integer. Blank lines and lines starting with "#" are ignored, and repeated (word, context) pairs are added up. Pairs whose total count is below the class's minimum pair count are then discarded, and all probabilities are computed from the remaining pairs only. Each remaining cell is weighted by its pointwise mutual information in bits (base-2 logarithm); only strictly positive values are kept, and words left without any positive cell are not part of the space. A malformed line raises ValueError naming its line number.

        Input-Output Arguments
        :param cls: type. The space class to instantiate; it also provides the minimum pair count.
        :param path: Union[str, PathLike]. Location of the pair-count file.
        :return: PPMISpace. A new space whose rows map each word to its positive PMI weights by context.
        """
        counts: Counter = Counter()
        with open(path, encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                fields = line.split("\t")
                if len(fields) != 3 or not fields[2].isdigit() or int(fields[2]) == 0:
                    raise ValueError(f"line {line_no}: expected 'word<TAB>context<TAB>count', got {line!r}")
                word, context, count = fields
                counts[word, context] += int(count)
        kept = {pair: n for pair, n in counts.items() if n >= cls.MIN_PAIR_COUNT}
        total = sum(kept.values())
        word_totals: Counter = Counter()
        context_totals: Counter = Counter()
        for (word, context), n in kept.items():
            word_totals[word] += n
            context_totals[context] += n
        rows: Dict[str, Dict[str, float]] = {}
        for (word, context), n in kept.items():
            pmi = math.log2(n * total / (word_totals[word] * context_totals[context]))
            if pmi > 0:
                rows.setdefault(word, {})[context] = pmi
        return cls(rows)

    def __contains__(self, word: str) -> bool:
        return word in self._rows

    def __len__(self) -> int:
        return len(self._rows)

    def words(self) -> List[str]:
        """All words of the space in alphabetical order."""
        return sorted(self._rows)

    def row(self, word: str) -> Dict[str, float]:
        """A copy of the word's sparse vector; raises KeyError for an unknown word."""
        return dict(self._rows[word])

    def weight(self, word: str, context: str) -> float:
        """The PPMI weight of one cell, 0.0 when the cell or the word is absent."""
        return self._rows.get(word, {}).get(context, 0.0)

    def cosine(self, first: str, second: str) -> float:
        """Cosine similarity of two known words' sparse vectors."""
        a, b = self._rows[first], self._rows[second]
        if len(a) > len(b):
            a, b = b, a
        dot = sum(v * b.get(ctx, 0.0) for ctx, v in a.items())
        return dot / (self._norms[first] * self._norms[second])

    def nearest(self, word: str, k: int = 3) -> List[Tuple[str, float]]:
        """The k most similar other words as (word, cosine), best first, ties alphabetical."""
        if word not in self._rows:
            raise KeyError(word)
        scored = [(other, self.cosine(word, other)) for other in self._rows if other != word]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:k]

    def iter_cells(self) -> Iterator[Tuple[str, str, float]]:
        """Yield every stored (word, context, weight) cell, words and contexts in sorted order."""
        for word in sorted(self._rows):
            for context in sorted(self._rows[word]):
                yield word, context, self._rows[word][context]
