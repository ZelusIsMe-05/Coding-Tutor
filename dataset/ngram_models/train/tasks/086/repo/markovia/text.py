"""Sentence markers and padding conventions shared by training and evaluation."""

from typing import List, Sequence

BOS = "<bos>"
EOS = "<eos>"


def pad_tokens(tokens: Sequence[str], order: int) -> List[str]:
    """Return the tokens with order - 1 BOS markers in front and a single EOS marker at the end."""
    return [BOS] * (order - 1) + list(tokens) + [EOS]


def strip_markers(tokens: Sequence[str]) -> List[str]:
    """Drop BOS and EOS markers from a token sequence."""
    return [token for token in tokens if token not in (BOS, EOS)]
