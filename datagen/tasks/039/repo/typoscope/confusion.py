"""Weighted edit distance whose costs are learned from observed typo corrections."""

from collections import Counter
from typing import Dict, Iterable, List, Tuple

Pair = Tuple[str, str]
GAP = ""


class ConfusionModel:
    """Edit distance whose substitution, insertion and deletion costs shrink as confusions are observed."""

    def __init__(self, floor: float = 0.25) -> None:
        if not 0.0 < floor <= 1.0:
            raise ValueError("floor must be in (0, 1]")
        self._floor = floor
        self._confusions: Counter = Counter()  # (typed, intended) -> times seen; GAP marks a gap
        self._cache: Dict[Pair, float] = {}

    def _align(self, typed: str, intended: str) -> List[Pair]:
        """Align two strings by unit-cost Levenshtein and return the (typed, intended) character pairs,
        matches included, with GAP on the missing side. Ties prefer substitution, then deletion."""
        rows, cols = len(typed), len(intended)
        table = [[0] * (cols + 1) for _ in range(rows + 1)]
        for i in range(rows + 1):
            table[i][0] = i
        for j in range(cols + 1):
            table[0][j] = j
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                mismatch = int(typed[i - 1] != intended[j - 1])
                table[i][j] = min(table[i - 1][j - 1] + mismatch, table[i - 1][j] + 1, table[i][j - 1] + 1)
        pairs: List[Pair] = []
        i, j = rows, cols
        while i or j:
            if i and j and table[i][j] == table[i - 1][j - 1] + int(typed[i - 1] != intended[j - 1]):
                pairs.append((typed[i - 1], intended[j - 1]))
                i, j = i - 1, j - 1
            elif i and table[i][j] == table[i - 1][j] + 1:
                pairs.append((typed[i - 1], GAP))
                i -= 1
            else:
                pairs.append((GAP, intended[j - 1]))
                j -= 1
        pairs.reverse()
        return pairs

    def edit_cost(self, typed: str, intended: str) -> float:
        """Cost of one edit: 0 for a match, otherwise 1 / (1 + times observed), never below the floor."""
        if typed == intended:
            return 0.0
        return max(self._floor, 1.0 / (1 + self._confusions[(typed, intended)]))

    def distance(self, typed: str, intended: str) -> float:
        """Weighted edit distance from the typed string to the intended one, memoized per pair."""
        key = (typed, intended)
        if key not in self._cache:
            prev = [0.0]
            for ch in intended:
                prev.append(prev[-1] + self.edit_cost(GAP, ch))
            for a in typed:
                cur = [prev[0] + self.edit_cost(a, GAP)]
                for j, b in enumerate(intended, 1):
                    cur.append(min(prev[j] + self.edit_cost(a, GAP),
                                   cur[j - 1] + self.edit_cost(GAP, b),
                                   prev[j - 1] + self.edit_cost(a, b)))
                prev = cur
            self._cache[key] = prev[-1]
        return self._cache[key]

    def observe(self, typed: str, intended: str, max_edits: int = 2) -> int:
        """
        Learns from one correction, where `typed` is what the user typed and `intended` is the word they meant. The two strings are aligned the same way as everywhere else in the model, and every aligned character pair whose two sides differ (substitutions, and insertions or deletions against a gap) is recorded as one more observation of that confusion, so the edit costs of those confusions shrink. Distances computed after the call, including distances between strings that were already compared before, reflect the newly learned costs. A correction that needs more than `max_edits` edits is treated as a different word rather than a typo and is ignored, and identical strings teach nothing; in both cases the model is left unchanged and 0 is returned.

        Input-Output Arguments
        :param self: ConfusionModel. An instance of the ConfusionModel class that holds the learned confusions and the distances computed so far.
        :param typed: str. The string as the user typed it.
        :param intended: str. The string the user meant to type.
        :param max_edits: int, optional. The largest number of edits a correction may need to still count as a typo. Defaults to 2.
        :return: int. The number of edits recorded by this call.
        """
        if typed == intended:
            return 0
        edits = Counter(pair for pair in self._align(typed, intended) if pair[0] != pair[1])
        total = sum(edits.values())
        if total > max_edits:
            return 0
        self._confusions.update(edits)
        self._cache.clear()
        return total

    def observe_all(self, corrections: Iterable[Pair], max_edits: int = 2) -> int:
        """Observe many (typed, intended) corrections; return the total number of edits recorded."""
        return sum(self.observe(typed, intended, max_edits) for typed, intended in corrections)

    def confusion_count(self, typed: str, intended: str) -> int:
        """How often `typed` was observed where `intended` was meant; "" stands for a gap."""
        return self._confusions[(typed, intended)]

    def top_confusions(self, n: int = 5) -> List[Tuple[Pair, int]]:
        """The n most frequently observed confusions with their counts, most frequent first."""
        return self._confusions.most_common(n)

    def closest(self, typed: str, candidates: Iterable[str]) -> str:
        """The candidate with the smallest learned distance to `typed`; ties are broken alphabetically."""
        return min(candidates, key=lambda word: (self.distance(typed, word), word))
