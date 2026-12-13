"""Bag-of-words feature extraction shared by the bagpipe classifiers."""

import re
from collections import Counter
from typing import Dict, Iterable, List

_TOKEN = re.compile(r"[a-z0-9']+")

STOPWORDS = frozenset({"a", "an", "and", "the", "of", "to", "in", "is", "it", "on", "for"})


def tokenize(text: str) -> List[str]:
    """Lower-case the text and return its word tokens; apostrophes are kept inside words only."""
    tokens = (tok.strip("'") for tok in _TOKEN.findall(text.lower()))
    return [tok for tok in tokens if tok]


def bag_of_words(text: str, drop_stopwords: bool = True) -> Counter:
    """Count the tokens of a text, optionally leaving out the shared stopword list."""
    tokens = tokenize(text)
    if drop_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    return Counter(tokens)


def binarize(bag: Dict[str, int]) -> Dict[str, int]:
    """Clip every positive count to 1, for presence/absence features."""
    return {feature: 1 for feature, count in bag.items() if count > 0}


def merge_bags(bags: Iterable[Counter]) -> Counter:
    """Sum several bags of words into one."""
    total: Counter = Counter()
    for bag in bags:
        total.update(bag)
    return total
