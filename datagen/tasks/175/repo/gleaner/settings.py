"""Project-wide configuration values for gleaner's training pipeline."""

# Labels with fewer training examples than this are dropped before encoding:
# below it the classifier cannot estimate a usable model for the class.
MIN_LABEL_SUPPORT = 3

# Every TEST_STRIDE-th encoded example is held out by the default split.
TEST_STRIDE = 5

# Additive smoothing used by the Naive Bayes trainer.
SMOOTHING = 1.0

# Longest document, in characters, that the featurizer reads.
MAX_TEXT_CHARS = 20_000
