"""Bag-of-words feature extraction shared by every winnow model."""

import re
from collections import Counter
from typing import Iterable, List

NUMBER_TOKEN = "<num>"
STOPWORDS = frozenset({"a", "an", "and", "are", "for", "in", "is", "of", "on", "or", "the", "to"})

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    """Lower-case the text and return its runs of letters, digits and apostrophes."""
    return _TOKEN_RE.findall(text.lower())


def bag_of_words(text: str) -> Counter:
    """Count the tokens of a text, skipping stopwords and folding every all-digit token into NUMBER_TOKEN."""
    bag: Counter = Counter()
    for token in tokenize(text):
        if token in STOPWORDS:
            continue
        bag[NUMBER_TOKEN if token.isdigit() else token] += 1
    return bag


def vocabulary(texts: Iterable[str], min_count: int = 1) -> List[str]:
    """Sorted features that occur at least `min_count` times across all the texts."""
    totals: Counter = Counter()
    for text in texts:
        totals.update(bag_of_words(text))
    return sorted(feature for feature, count in totals.items() if count >= min_count)
