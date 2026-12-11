"""Bag-of-words feature extraction shared by training and scoring."""

import re
from collections import Counter
from typing import Dict, Iterable, List

_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+")

NUMBER_TOKEN = "<num>"
STOPWORDS = frozenset({
    "a", "an", "and", "are", "at", "be", "for", "in", "is", "it",
    "of", "on", "or", "the", "this", "to", "we", "you", "your",
})


def tokenize(text: str) -> List[str]:
    """Lower-case the text and split it into letter runs and digit runs; every digit run becomes NUMBER_TOKEN."""
    tokens = []
    for match in _TOKEN_RE.finditer(text.lower()):
        piece = match.group()
        tokens.append(NUMBER_TOKEN if piece.isdigit() else piece)
    return tokens


def bag_of_words(text: str) -> Counter:
    """Count the tokens of a text, leaving out stopwords and single-letter tokens."""
    return Counter(tok for tok in tokenize(text) if len(tok) > 1 and tok not in STOPWORDS)


def document_frequencies(texts: Iterable[str]) -> Dict[str, int]:
    """Number of texts in which each feature occurs at least once."""
    df: Counter = Counter()
    for text in texts:
        df.update(set(bag_of_words(text)))
    return dict(df)
