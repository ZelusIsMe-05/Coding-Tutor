"""Tunable defaults shared by sequitur models."""

# Default n-gram order of a new model.
DEFAULT_ORDER = 3

# Training words seen fewer times than this are replaced by the unknown-word symbol.
MIN_WORD_COUNT = 2

# A greedy completion only goes on while its best next word holds at least this
# share of all continuations observed after the current context.
MIN_PREDICTION_SHARE = 0.35

# Upper bound on how many words a suggestion box may show at once.
MAX_SUGGESTIONS = 8
