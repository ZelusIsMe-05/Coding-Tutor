"""Project-wide settings for pareword's stemmers and analyzers."""

# Shortest stem, in letters, that a suffix rule may leave behind (replacement included).
MIN_STEM_LETTERS = 3

# Longer tokens are assumed to be URLs, hashes or junk and are passed through unanalyzed.
MAX_WORD_LETTERS = 40

# Letters that are always vowels; 'y' is decided by its position (see pareword.phonology).
VOWEL_LETTERS = "aeiou"
