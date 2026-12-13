"""Turning raw text into bag-of-words features."""

import re
from collections import Counter
from typing import List

NEGATORS = frozenset({"not", "no", "never", "nothing", "nobody", "nor", "cannot"})
CLAUSE_PUNCTUATION = frozenset(".,;:!?")
NEGATION_PREFIX = "NOT_"

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[.,;:!?]")


def tokenize(text: str) -> List[str]:
    """Lower-case the text and split it into word tokens and clause punctuation marks."""
    return _TOKEN.findall(text.lower())


def is_negator(token: str) -> bool:
    """True for explicit negation words and for contractions ending in n't (wasn't, don't)."""
    return token in NEGATORS or token.endswith("n't")


def featurize(text: str) -> Counter:
    """Bag-of-words counts with negation scope marking.

    Every word that follows a negator, up to the next clause punctuation mark, is counted
    with the NOT_ prefix ("not good" -> not, NOT_good). Negators themselves are counted as
    plain words and punctuation is not counted at all.
    """
    counts: Counter = Counter()
    negated = False
    for token in tokenize(text):
        if token in CLAUSE_PUNCTUATION:
            negated = False
            continue
        if is_negator(token):
            counts[token] += 1
            negated = True
            continue
        counts[NEGATION_PREFIX + token if negated else token] += 1
    return counts


def vocabulary_of(texts: List[str]) -> List[str]:
    """Sorted list of every feature produced by featurize over the given texts."""
    features = set()
    for text in texts:
        features.update(featurize(text))
    return sorted(features)
