"""Tokenization used to turn raw sentences into vocabulary items."""

import re
from typing import List

#: Placeholder row for words below the frequency threshold.
OOV = "<oov>"

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)*")


def tokenize(sentence: str) -> List[str]:
    """Lower-case a sentence and return its alphabetic word tokens.

    Digits and punctuation are dropped; inner apostrophes ("don't") are kept.
    """
    return _WORD.findall(sentence.lower())
