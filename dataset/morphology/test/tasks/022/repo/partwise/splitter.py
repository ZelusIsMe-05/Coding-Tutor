"""Dictionary-based splitting of closed compounds such as "Arbeitszimmer"."""

from collections import Counter
from dataclasses import InitVar, dataclass, field
from typing import FrozenSet, Iterable, List, Tuple

from partwise.spelling import fold

# linking elements that may join the two parts of a compound, tried in this order
LINKERS: Tuple[str, ...] = ("s", "es", "n", "en", "er", "e")


@dataclass(frozen=True)
class Split:
    """One analysed word: its original spelling and the parts it was split into."""

    word: str
    parts: Tuple[str, ...]

    @property
    def is_compound(self) -> bool:
        return len(self.parts) > 1


@dataclass
class CompoundSplitter:
    """Splits two-part compounds into lexicon words; lexicon words shorter than min_length are ignored."""

    words: InitVar[Iterable[str]]
    min_length: int = 3
    _lexicon: FrozenSet[str] = field(init=False, repr=False, default=frozenset())

    def __post_init__(self, words: Iterable[str]) -> None:
        self._lexicon = frozenset(w for w in map(fold, words) if len(w) >= self.min_length)

    def __contains__(self, word: str) -> bool:
        return fold(word) in self._lexicon

    def split(self, word: str) -> List[str]:
        """
        Splits a compound word into two words of the splitter's lexicon. The word is first normalized the same way as the lexicon, and the parts are returned in that normalized spelling. A word that is itself in the lexicon is returned whole. Otherwise the word is cut into a known first part and a known second part, which may be joined by one of the project's linking elements; the linking element is left out of the result. When several splits are possible, the one with the shortest first part wins, and for the same first part a direct join is preferred over a linking element. A word that cannot be split comes back as a single normalized part.

        Input-Output Arguments
        :param self: CompoundSplitter. The splitter that holds the lexicon of known words.
        :param word: str. The word to split, in any capitalization, possibly with umlauts or hyphens.
        :return: List[str]. Either [first part, second part] or a list holding the whole normalized word.
        """
        form = fold(word)
        if form in self._lexicon:
            return [form]
        for cut in range(1, len(form)):
            head, rest = form[:cut], form[cut:]
            if head not in self._lexicon:
                continue
            for linker in ("",) + LINKERS:
                if rest.startswith(linker) and rest[len(linker):] in self._lexicon:
                    return [head, rest[len(linker):]]
        return [form]

    def analyze(self, words: Iterable[str]) -> List[Split]:
        """Split several words and keep each original spelling next to its parts."""
        return [Split(word, tuple(self.split(word))) for word in words]

    def head_counts(self, words: Iterable[str]) -> Counter:
        """Count how often each lexicon word appears as the last part of a compound."""
        return Counter(split.parts[-1] for split in self.analyze(words) if split.is_compound)
