"""Suffix stripping and suffix productivity statistics."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

from wordlathe.units import per_million

# Derivational and inflectional suffixes known to the stripper.
SUFFIXES = (
    "ization", "ation", "ness", "less", "ment", "able", "ful",
    "ing", "ity", "est", "ly", "er", "ed", "s",
)
# Shortest stem a suffix may leave behind ("being" keeps its "ing").
MIN_STEM = 3

# Longest suffixes are tried first; equally long ones in alphabetical order.
_BY_LENGTH = sorted(SUFFIXES, key=lambda suffix: (-len(suffix), suffix))


@dataclass(frozen=True)
class SuffixStat:
    """Productivity figures for one suffix: distinct words carrying it and their frequency per million words."""

    suffix: str
    types: int
    per_million: float


def split_suffix(word: str) -> Optional[Tuple[str, str]]:
    """Split a lower-case word into (stem, suffix), or return None if no suffix applies.

    The longest listed suffix that leaves a stem of at least MIN_STEM letters wins;
    a final 's' after another 's' ("glass") is not a suffix.
    """
    for suffix in _BY_LENGTH:
        if not word.endswith(suffix) or len(word) - len(suffix) < MIN_STEM:
            continue
        if suffix == "s" and word.endswith("ss"):
            continue
        return word[: -len(suffix)], suffix
    return None


def stem(word: str) -> str:
    """Strip suffixes repeatedly until none applies ('hopelessness' -> 'hope')."""
    word = word.lower()
    while True:
        split = split_suffix(word)
        if split is None:
            return word
        word = split[0]


def word_families(words: Iterable[str]) -> Dict[str, List[str]]:
    """Group words by their fully stripped stem; groups and their members are sorted."""
    groups: Dict[str, Set[str]] = defaultdict(set)
    for word in words:
        groups[stem(word)].add(word.lower())
    return {root: sorted(members) for root, members in sorted(groups.items())}


def parse_rows(lines: Iterable[str]) -> Iterator[Tuple[str, int]]:
    """Read 'word<TAB>count' lines; blank lines and lines starting with '#' are skipped."""
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        word, count = line.split("\t")
        yield word, int(count)


def suffix_profile(rows: Iterable[Tuple[str, int]], min_types: int = 2) -> List[SuffixStat]:
    """
    Measures how productive each suffix is in a frequency list. Words are matched case-insensitively and split into stem and suffix by the project's suffix-stripping rules; words that carry no recognized suffix are ignored, and rows that repeat a word add up their counts. For each suffix the result reports how many distinct words carry it and how often those words occur, converted from the raw corpus counts of the rows into the lexicon's per-million-words unit and rounded to two decimals. Suffixes carried by fewer than min_types distinct words are left out. The most frequent suffix comes first; equal frequencies are ordered by more distinct words first, then alphabetically by suffix. Raises ValueError if min_types is smaller than 1.

    Input-Output Arguments
    :param rows: Iterable[Tuple[str, int]]. (word, raw corpus count) pairs, for example from parsed lexicon lines.
    :param min_types: int, optional. The minimum number of distinct words a suffix needs to be reported. Defaults to 2.
    :return: List[SuffixStat]. One entry per reported suffix, most frequent first. Empty if no suffix qualifies.
    """
    if min_types < 1:
        raise ValueError("min_types must be at least 1")
    carriers: Dict[str, Set[str]] = defaultdict(set)
    totals: Dict[str, int] = defaultdict(int)
    for word, count in rows:
        word = word.strip().lower()
        split = split_suffix(word)
        if split is None:
            continue
        suffix = split[1]
        carriers[suffix].add(word)
        totals[suffix] += count
    stats = [
        SuffixStat(suffix, len(words), round(per_million(totals[suffix]), 2))
        for suffix, words in carriers.items()
        if len(words) >= min_types
    ]
    stats.sort(key=lambda stat: (-stat.per_million, -stat.types, stat.suffix))
    return stats


def format_profile(stats: Iterable[SuffixStat]) -> str:
    """Render a profile as aligned lines: suffix, distinct words, frequency per million."""
    return "\n".join(f"-{stat.suffix:<8}{stat.types:>5}{stat.per_million:>10.2f}" for stat in stats)
