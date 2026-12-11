"""Project-wide settings for comparo."""

# Adjectives with at most this many syllables form their degrees with -er/-est;
# longer ones use more/most. Chosen to match the house style guide.
SYNTHETIC_LIMIT = 2

# Adjectives that take more/most even though they are short enough for -er/-est.
ALWAYS_MORE = ("fun", "real", "right", "wrong", "afraid", "aware", "alone")
