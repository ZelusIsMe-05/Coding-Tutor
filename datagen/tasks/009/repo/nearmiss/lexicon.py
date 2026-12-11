"""Fuzzy name lookup for gazetteers and author lists.

Names are stored in their validated form and grouped into blocks that share a
phonetic key, so a query is only ever compared with the names of its own block.
Within a block, names are scored with an alignment cost that forgives vowel
confusions and swapped neighbouring letters.
"""

from collections import Counter
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from nearmiss.validation import TermError, validate_term

VOWELS = frozenset("aeiou")
KEY_LENGTH = 4

_CONSONANT_CLASSES = {
    "bfpv": "1",
    "cgjkqsxz": "2",
    "dt": "3",
    "l": "4",
    "mn": "5",
    "r": "6",
}
_DIGIT_OF = {letter: digit for letters, digit in _CONSONANT_CLASSES.items() for letter in letters}


def phonetic_key(term: str) -> str:
    """Soundex-style key: the first letter, then the class digits of later consonants.

    Neighbouring letters of one class give one digit (h and w do not separate them,
    vowels do); the key is cut or zero-padded to KEY_LENGTH characters.
    """
    letters = [ch for ch in term if ch.isalpha()]
    if not letters:
        return ""
    digits: List[str] = []
    previous = _DIGIT_OF.get(letters[0], "")
    for letter in letters[1:]:
        digit = _DIGIT_OF.get(letter, "")
        if digit and digit != previous:
            digits.append(digit)
        if letter not in "hw":
            previous = digit
    return (letters[0] + "".join(digits) + "0" * KEY_LENGTH)[:KEY_LENGTH]


class FuzzyLexicon:
    """A set of names that answers approximate lookups within a cost tolerance."""

    def __init__(self, tolerance: float = 1.0, swap_cost: float = 0.5) -> None:
        if tolerance < 0:
            raise ValueError("tolerance must not be negative")
        if not 0 < swap_cost <= 2:
            raise ValueError("swap_cost must lie in (0, 2]")
        self._tolerance = tolerance
        self._swap_cost = swap_cost
        self._blocks: Dict[str, Set[str]] = {}
        self._hits: Counter = Counter()

    @classmethod
    def from_names(cls, names: Iterable[str], **options: float) -> "FuzzyLexicon":
        """Build a lexicon holding every name; options go to the constructor."""
        lexicon = cls(**options)
        lexicon.add_many(names)
        return lexicon

    def add(self, name: str) -> str:
        """Validate a name, file it under its phonetic key and return the stored form."""
        term = validate_term(name)
        self._blocks.setdefault(phonetic_key(term), set()).add(term)
        return term

    def add_many(self, names: Iterable[str]) -> List[str]:
        """Add several names and return their stored forms in input order."""
        return [self.add(name) for name in names]

    def discard(self, name: str) -> bool:
        """Remove a stored name and its hits; return whether anything was removed."""
        try:
            term = validate_term(name)
        except TermError:
            return False
        key = phonetic_key(term)
        block = self._blocks.get(key)
        if not block or term not in block:
            return False
        block.remove(term)
        if not block:
            del self._blocks[key]
        self._hits.pop(term, None)
        return True

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        try:
            term = validate_term(name)
        except TermError:
            return False
        return term in self._blocks.get(phonetic_key(term), set())

    def __len__(self) -> int:
        return sum(len(block) for block in self._blocks.values())

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(name for block in self._blocks.values() for name in block))

    def block_sizes(self) -> Dict[str, int]:
        """Number of stored names under each phonetic key, keys in sorted order."""
        return {key: len(block) for key, block in sorted(self._blocks.items())}

    def _cost(self, source: str, target: str) -> float:
        """Alignment cost from source to target.

        Insertions, deletions and substitutions cost 1, but a vowel replaced by another
        vowel costs 0.5 and two swapped neighbouring letters cost the swap cost.
        """
        rows, cols = len(source) + 1, len(target) + 1
        table = [[0.0] * cols for _ in range(rows)]
        for i in range(rows):
            table[i][0] = float(i)
        for j in range(cols):
            table[0][j] = float(j)
        for i in range(1, rows):
            for j in range(1, cols):
                a, b = source[i - 1], target[j - 1]
                if a == b:
                    substitution = 0.0
                elif a in VOWELS and b in VOWELS:
                    substitution = 0.5
                else:
                    substitution = 1.0
                best = min(
                    table[i - 1][j] + 1.0,
                    table[i][j - 1] + 1.0,
                    table[i - 1][j - 1] + substitution,
                )
                if i > 1 and j > 1 and a == target[j - 2] and source[i - 2] == b:
                    best = min(best, table[i - 2][j - 2] + self._swap_cost)
                table[i][j] = best
        return table[-1][-1]

    def match_all(self, queries: Iterable[str]) -> Dict[str, Set[str]]:
        """
        Looks up many queries at once. Every query is validated and normalized exactly like the names stored in the lexicon; if any query is invalid, the project's name validation error (carrying its reason code) propagates before anything is looked up or recorded. Queries that normalize to the same text are looked up only once. A query is compared only with the stored names that share its phonetic key, and such a name matches when its alignment cost to the query is within the lexicon's tolerance (inclusive). Each name that matches a distinct query gains one hit in the lexicon's hit ranking.

        Input-Output Arguments
        :param self: FuzzyLexicon. The lexicon that holds the stored names grouped by phonetic key, the tolerance, the cost settings and the hit counts.
        :param queries: Iterable[str]. Raw query strings, possibly with capitals, accents, apostrophes or hyphens.
        :return: Dict[str, Set[str]]. Maps every normalized query to the set of stored names it matches; the set is empty when nothing matches, and an empty input gives an empty dict.
        """
        terms = {validate_term(query) for query in queries}
        matches = {
            term: {
                name
                for name in self._blocks.get(phonetic_key(term), set())
                if self._cost(term, name) <= self._tolerance
            }
            for term in terms
        }
        self._hits.update(name for found in matches.values() for name in found)
        return matches

    def top_hits(self, n: int = 5) -> List[Tuple[str, int]]:
        """The n most often matched names with their hit counts, most hits first, ties alphabetical."""
        if n <= 0:
            return []
        ranked = sorted(self._hits.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:n]

    def reset_hits(self) -> None:
        """Forget every recorded hit."""
        self._hits.clear()

    def closest(self, query: str) -> Optional[str]:
        """The cheapest stored name for a query if it is within tolerance, else None; ties go alphabetical."""
        term = validate_term(query)
        scored = sorted(
            (self._cost(term, name), name) for name in self._blocks.get(phonetic_key(term), set())
        )
        if scored and scored[0][0] <= self._tolerance:
            return scored[0][1]
        return None


def build_lexicon(lines: Iterable[str], tolerance: float = 1.0) -> Tuple[FuzzyLexicon, List[str]]:
    """Build a lexicon from a name list, skipping blank and '#' lines; also return the rejected lines."""
    lexicon = FuzzyLexicon(tolerance=tolerance)
    rejected: List[str] = []
    for line in lines:
        name = line.strip()
        if not name or name.startswith("#"):
            continue
        try:
            lexicon.add(name)
        except TermError:
            rejected.append(name)
    return lexicon, rejected
