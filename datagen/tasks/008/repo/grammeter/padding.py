"""Sentence boundary markers."""

from typing import List, Sequence

START = "<s>"
END = "</s>"


def pad(tokens: Sequence[str], n: int) -> List[str]:
    """Surround a sentence with n - 1 start markers and a single end marker."""
    return [START] * (n - 1) + list(tokens) + [END]
