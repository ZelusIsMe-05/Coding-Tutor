"""A small suffix-stripping stemmer and the prose checks built on it."""

from collections import Counter, deque
from typing import Dict, Iterable, List, Tuple

from rootline.cleaning import clean_word

# Stems shorter than this are mostly function words ("the", "and", "was").
MIN_STEM_LENGTH = 4

# (suffix, replacement) pairs; the first suffix that matches is applied.
_SUFFIX_RULES: Tuple[Tuple[str, str], ...] = (
    ("ational", "ate"),
    ("fulness", "ful"),
    ("iveness", "ive"),
    ("iness", "y"),
    ("ingly", ""),
    ("ness", ""),
    ("ment", ""),
    ("ings", ""),
    ("ing", ""),
    ("ies", "y"),
    ("ied", "y"),
    ("ily", "y"),
    ("sses", "ss"),
    ("ed", ""),
    ("ly", ""),
    ("ss", "ss"),
    ("s", ""),
)
_MIN_REMAINDER = 3
_KEEP_DOUBLE = frozenset("lsz")
_VOWELS = frozenset("aeiou")


def _undouble(stem: str) -> str:
    """Drop one letter of a doubled final consonant, except l, s and z ("stopp" -> "stop")."""
    last = stem[-1:]
    if len(stem) >= 2 and stem[-2] == last and last not in _VOWELS and last not in _KEEP_DOUBLE:
        return stem[:-1]
    return stem


def stem(word: str) -> str:
    """Strip the first matching suffix rule from a cleaned word.

    A suffix is only removed when at least three letters remain, and a doubled
    final consonant left behind is undoubled. Words that match no rule are
    returned unchanged.
    """
    for suffix, replacement in _SUFFIX_RULES:
        if word.endswith(suffix) and len(word) - len(suffix) >= _MIN_REMAINDER:
            return _undouble(word[: len(word) - len(suffix)] + replacement)
    return word


def stem_tokens(tokens: Iterable[str]) -> List[str]:
    """Clean and stem raw tokens, dropping the ones that clean to nothing."""
    return [stem(word) for word in map(clean_word, tokens) if word]


def repeated_stems(tokens: Iterable[str], window: int = 10) -> List[Tuple[int, str]]:
    """
    Finds content words that repeat the stem of a word used shortly before, the way a style checker flags clumsy repetition ("walked ... walking"). Every token is cleaned and stemmed the same way as everywhere else in the package. Tokens that clean to nothing, and tokens whose stem is shorter than the project's minimum stem length, are ignored entirely: they are never reported and take no place in the window. A kept token is reported when its stem occurs among the stems of the previous window kept tokens. Raises ValueError if window is smaller than 1.

    Input-Output Arguments
    :param tokens: Iterable[str]. Raw tokens of a text, in order, possibly with punctuation, capitals or accents.
    :param window: int, optional. How many preceding kept words to look back over. Defaults to 10.
    :return: List[Tuple[int, str]]. For every repetition, the index of the token in tokens and its stem, in text order.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    recent: deque = deque(maxlen=window)
    repeats: List[Tuple[int, str]] = []
    for index, token in enumerate(tokens):
        root = stem(clean_word(token))
        if len(root) < MIN_STEM_LENGTH:
            continue
        if root in recent:
            repeats.append((index, root))
        recent.append(root)
    return repeats


def stem_frequencies(tokens: Iterable[str]) -> Counter:
    """Count how often each stem of a meaningful length occurs."""
    return Counter(root for root in stem_tokens(tokens) if len(root) >= MIN_STEM_LENGTH)


def variants_by_stem(tokens: Iterable[str]) -> Dict[str, List[str]]:
    """Group the distinct cleaned word forms under their stem, in first-seen order."""
    groups: Dict[str, List[str]] = {}
    for word in map(clean_word, tokens):
        if not word:
            continue
        forms = groups.setdefault(stem(word), [])
        if word not in forms:
            forms.append(word)
    return groups
