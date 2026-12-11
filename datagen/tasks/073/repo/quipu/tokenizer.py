"""Word tokenizer with Penn-style clitic splitting, URL masking and character offsets."""

from __future__ import annotations

from collections import Counter
from itertools import accumulate, chain, pairwise
from typing import Iterable, List, Optional, Tuple

from quipu.scanner import scan

Token = Tuple[str, int, int]
"""A token as (text, start, end): offsets point into the raw input, end exclusive."""

DEFAULT_URL_MASK = "<url>"

# Contraction endings that become tokens of their own. "n't" is listed first so
# that "can't" splits as "ca" + "n't" rather than at the apostrophe.
_CLITICS = ("n't", "'ll", "'re", "'ve", "'m", "'d", "'s")


def split_clitic(word: str) -> List[str]:
    """Split a contraction into host and clitic the Penn Treebank way.

    "can't" -> ["ca", "n't"], "they're" -> ["they", "'re"]. Curly apostrophes
    count as straight ones; words without a known clitic come back whole.
    """
    plain = word.lower().replace("’", "'")
    for clitic in _CLITICS:
        if plain.endswith(clitic) and len(plain) > len(clitic):
            cut = len(word) - len(clitic)
            return [word[:cut], word[cut:]]
    return [word]


class Tokenizer:
    """Configurable word tokenizer that reports where every token came from."""

    def __init__(
        self,
        lowercase: bool = True,
        url_mask: Optional[str] = DEFAULT_URL_MASK,
        keep_punct: bool = True,
    ) -> None:
        self._lowercase = lowercase
        self._url_mask = url_mask
        skip = {"space"}
        if not keep_punct:
            skip.add("punct")
        self._skip_kinds = frozenset(skip)

    def __repr__(self) -> str:
        return (
            f"Tokenizer(lowercase={self._lowercase}, url_mask={self._url_mask!r}, "
            f"keep_punct={'punct' not in self._skip_kinds})"
        )

    def _fold(self, piece: str) -> str:
        """Lower-case a piece when folding is on, but leave all-caps acronyms like "NASA" alone."""
        if not self._lowercase or (len(piece) > 1 and piece.isupper()):
            return piece
        return piece.lower()

    def locate_tokens(self, text: str) -> List[Token]:
        """
        Tokenizes raw text and reports, for every token, the character span it came from. Whitespace never produces tokens, and punctuation is dropped when the tokenizer was configured without it. A URL becomes a single token covering the whole URL, whose text is the tokenizer's URL mask, or the URL exactly as written when masking is turned off. Words are split into host and clitic the way the module splits contractions, and each part gets its own span. Every other token text is case-folded according to the tokenizer's settings, which keep all-caps acronyms intact. Offsets always refer to the original text, with the end exclusive.

        Input-Output Arguments
        :param self: Tokenizer. The configured tokenizer (case folding, URL mask, punctuation handling).
        :param text: str. The raw input text.
        :return: List[Tuple[str, int, int]]. One (token, start, end) triple per token, in text order.
        """
        tokens = []
        for start, kind, piece in scan(text):
            if kind in self._skip_kinds:
                continue
            if kind == "url":
                shown = piece if self._url_mask is None else self._url_mask
                tokens.append((shown, start, start + len(piece)))
                continue
            parts = split_clitic(piece) if kind == "word" else [piece]
            edges = accumulate(map(len, parts), initial=start)
            for part, (lo, hi) in zip(parts, pairwise(edges)):
                tokens.append((self._fold(part), lo, hi))
        return tokens

    def tokens(self, text: str) -> List[str]:
        """Token texts only, without their offsets."""
        return [token for token, _, _ in self.locate_tokens(text)]

    def vocabulary(self, texts: Iterable[str]) -> Counter:
        """Token frequencies over many texts."""
        return Counter(chain.from_iterable(self.tokens(text) for text in texts))

    def coverage(self, text: str) -> float:
        """Share of non-space characters that ended up inside some token."""
        visible = sum(1 for ch in text if not ch.isspace())
        if not visible:
            return 1.0
        covered = sum(end - start for _, start, end in self.locate_tokens(text))
        return covered / visible
