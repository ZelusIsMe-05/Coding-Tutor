"""Unsupervised suffix discovery from a plain word list (the signature method)."""

from collections import Counter, defaultdict
from typing import DefaultDict, Dict, Iterable, List, Set, Tuple

Signature = Tuple[str, ...]


class SuffixInducer:
    """Learns sets of endings shared by several stems, e.g. ('', 'ed', 's') for walk and jump."""

    def __init__(self, min_stem: int = 4) -> None:
        if min_stem < 1:
            raise ValueError("min_stem must be positive")
        # Short stems split too eagerly ('ca' + 't', 'tal' + 'k'), so they are never cut off.
        self._min_stem = min_stem
        self._table: Dict[Signature, List[str]] = {}

    def fit(self, words: Iterable[str]) -> "SuffixInducer":
        """Learn the signature table from a word list and return the inducer itself."""
        self._table = self.find_signatures(words)
        return self

    def find_signatures(self, words: Iterable[str]) -> Dict[Tuple[str, ...], List[str]]:
        """
        Finds the suffix signatures of a word list. Words are stripped and lower-cased, repeats count once, and words that are not purely alphabetic are ignored. Every word is cut into a stem and an ending at each position that leaves a stem at least as long as the inducer's minimum stem length; the cut after the last letter is included and gives the empty ending ''. A stem seen with at least two different endings gets a signature: the tuple of its endings in sorted order. Only signatures shared by at least two stems are kept.

        Input-Output Arguments
        :param self: SuffixInducer. An instance of the SuffixInducer class, which holds the minimum stem length.
        :param words: Iterable[str]. The word list to analyse.
        :return: Dict[Tuple[str, ...], List[str]]. Maps each shared signature to its stems in alphabetical order. Empty if no signature is shared.
        """
        vocabulary = {word.strip().lower() for word in words}
        vocabulary = {word for word in vocabulary if word.isalpha()}
        endings: DefaultDict[str, Set[str]] = defaultdict(set)
        for word in vocabulary:
            for cut in range(self._min_stem, len(word) + 1):
                endings[word[:cut]].add(word[cut:])
        table: DefaultDict[Tuple[str, ...], List[str]] = defaultdict(list)
        for stem, suffixes in endings.items():
            if len(suffixes) >= 2:
                table[tuple(sorted(suffixes))].append(stem)
        return {signature: sorted(stems) for signature, stems in table.items() if len(stems) >= 2}

    def suffix_counts(self) -> Counter:
        """Count, for every learned non-empty suffix, how many stems take it."""
        counts: Counter = Counter()
        for signature, stems in self._table.items():
            for suffix in signature:
                if suffix:
                    counts[suffix] += len(stems)
        return counts

    def segment(self, word: str) -> Tuple[str, str]:
        """Split a word into (stem, suffix) using the longest learned suffix; (word, '') if none fits."""
        word = word.lower()
        best = (word, "")
        for signature, stems in self._table.items():
            for stem in stems:
                suffix = word[len(stem):]
                if word.startswith(stem) and suffix in signature and len(suffix) > len(best[1]):
                    best = (stem, suffix)
        return best
