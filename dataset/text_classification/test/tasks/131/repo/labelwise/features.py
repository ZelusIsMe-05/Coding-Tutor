"""Tokenization and bag-of-words features for document classification."""

import re
from collections import Counter
from typing import List

STOPWORDS = frozenset({
    "a", "all", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "i", "in", "is", "it", "its", "of", "on", "or", "so", "that", "the", "this",
    "to", "was", "were", "with",
})

# Words that flip the polarity of the rest of their clause.
NEGATORS = frozenset({"not", "no", "never"})

_PIECE = re.compile(r"[a-z]+|[.,;:!?]")


def tokenize(text: str) -> List[str]:
    """Lower-case the text and return its alphabetic words, without stopwords, digits or punctuation.

    Words that follow 'not', 'no' or 'never' up to the next punctuation mark get a 'not_'
    prefix ("not boring." -> ['not_boring']); the negating word itself is dropped.
    """
    tokens: List[str] = []
    negated = False
    for piece in _PIECE.findall(text.lower()):
        if not piece.isalpha():
            negated = False
        elif piece in NEGATORS:
            negated = True
        elif piece not in STOPWORDS:
            tokens.append("not_" + piece if negated else piece)
    return tokens


def bag_of_words(text: str) -> Counter:
    """Token counts of a text, tokenized with tokenize."""
    return Counter(tokenize(text))
