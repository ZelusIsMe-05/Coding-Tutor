"""Closed word lists used by the tokenizer."""

from typing import Tuple

# Clitics split off the end of a word, checked in this order.
CONTRACTION_SUFFIXES: Tuple[str, ...] = ("n't", "'re", "'ve", "'ll", "'s", "'d", "'m")

# Title abbreviations that keep their final period when followed by one.
TITLE_ABBREVIATIONS: Tuple[str, ...] = ("Prof", "Mrs", "Mr", "Ms", "Dr", "St", "Jr", "vs", "etc")

# Characters that may end a sentence.
SENTENCE_FINAL = frozenset(".!?")
