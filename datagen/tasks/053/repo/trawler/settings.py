"""Tunable settings shared by the trawler index and the search front end."""

# Term-frequency saturation for BM25.
BM25_K1 = 1.5

# Strength of document-length normalization for BM25 (0 = none, 1 = full).
BM25_B = 0.75

# Analyzed tokens shorter than this are never indexed or searched.
MIN_TERM_LENGTH = 2

# Hits scoring below this fraction of the best hit's score are treated as noise.
RELATIVE_CUTOFF = 0.42

# Words the analyzer throws away.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "the", "to", "was", "were", "with",
})
