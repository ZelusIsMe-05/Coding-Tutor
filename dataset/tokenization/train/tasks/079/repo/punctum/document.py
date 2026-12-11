"""Offset-preserving tokenization.

A Document keeps the raw text next to its tokens, so callers can move between
character offsets (as produced by editors and annotation tools) and tokens (as
consumed by the rest of punctum) in both directions.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from punctum.errors import AtomicSplitError, OffsetError
from punctum.normalize import ABBREVIATIONS, canonical_form, fold_quotes

# Kinds of tokens that a character span is never allowed to cut.
ATOMIC_KINDS = frozenset({"url", "email", "handle"})

# Penn-Treebank style clitics, matched against a quote-folded, lower-cased word.
_CLITICS = ("n't", "'ll", "'re", "'ve", "'s", "'d", "'m")

# Order matters: earlier patterns win when several match at the same position.
_PATTERNS = (
    ("url", r"(?:https?://|www\.)[^\s<>\"]*[^\s<>\"'’.,;:!?)\]]"),
    ("email", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("handle", r"[@#]\w+"),
    ("number", r"\d+(?:[.,]\d+)*(?!\w)"),
    ("word", r"\w+(?:[-'’]\w+)*"),
    ("punct", r"[^\w\s]"),
)
_TOKEN_RE = re.compile("|".join(f"(?P<{kind}>{pattern})" for kind, pattern in _PATTERNS))

_SENTENCE_FINAL = frozenset({".", "!", "?"})


@dataclass(frozen=True)
class Token:
    """A token and its half-open character span [start, end) in the source text."""

    text: str
    start: int
    end: int
    kind: str

    @property
    def is_atomic(self) -> bool:
        """True for URLs, e-mail addresses and @/# handles, which a span may not cut."""
        return self.kind in ATOMIC_KINDS

    def __len__(self) -> int:
        return self.end - self.start


def _clitic_cut(word: str) -> int:
    """Length of the part of a word before a trailing clitic (len(word) if there is none)."""
    folded = fold_quotes(word).lower()
    for clitic in _CLITICS:
        if folded.endswith(clitic) and len(folded) > len(clitic):
            return len(word) - len(clitic)
    return len(word)


def scan_tokens(text: str) -> List[Token]:
    """Tokenize raw text, keeping offsets; a contraction yields a word token and a clitic token."""
    tokens: List[Token] = []
    for match in _TOKEN_RE.finditer(text):
        kind = match.lastgroup or "punct"
        start, end = match.span()
        if kind == "word":
            cut = start + _clitic_cut(match.group())
            if cut < end:
                tokens.append(Token(text[start:cut], start, cut, "word"))
                tokens.append(Token(text[cut:end], cut, end, "clitic"))
                continue
        tokens.append(Token(match.group(), start, end, kind))
    return tokens


class Document:
    """Raw text together with its tokens and sorted offset tables for fast lookups."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._tokens: List[Token] = scan_tokens(text)
        # Tokens never overlap, so both tables are sorted and can be bisected.
        self._starts: List[int] = [tok.start for tok in self._tokens]
        self._ends: List[int] = [tok.end for tok in self._tokens]

    @classmethod
    def from_lines(cls, lines: Iterable[str]) -> "Document":
        """Build a document from lines, joined with single newlines."""
        return cls("\n".join(line.rstrip("\r\n") for line in lines))

    def __len__(self) -> int:
        return len(self._tokens)

    def __iter__(self) -> Iterator[Token]:
        return iter(self._tokens)

    def __getitem__(self, index: int) -> Token:
        return self._tokens[index]

    def __repr__(self) -> str:
        preview = self.text if len(self.text) <= 30 else self.text[:27] + "..."
        return f"Document({preview!r}, tokens={len(self._tokens)})"

    def _check_offset(self, offset: int) -> None:
        """Raise OffsetError unless 0 <= offset <= len(text)."""
        if not 0 <= offset <= len(self.text):
            raise OffsetError(offset, len(self.text))

    def token_at(self, offset: int) -> Optional[Token]:
        """Return the token covering a character offset, or None if the offset is on whitespace."""
        self._check_offset(offset)
        index = bisect_right(self._starts, offset) - 1
        if index >= 0 and offset < self._ends[index]:
            return self._tokens[index]
        return None

    def index_after(self, offset: int) -> int:
        """Index of the first token that starts at or after a character offset."""
        self._check_offset(offset)
        return bisect_left(self._starts, offset)

    def sentence_spans(self) -> List[Tuple[int, int]]:
        """Token index ranges [first, stop) of the sentences.

        A sentence ends after '.', '!' or '?', except that a '.' right after a
        known abbreviation does not end it. Trailing tokens form a last sentence.
        """
        spans: List[Tuple[int, int]] = []
        first = 0
        for i, tok in enumerate(self._tokens):
            if tok.text not in _SENTENCE_FINAL:
                continue
            if tok.text == "." and i > first and canonical_form(self._tokens[i - 1].text) in ABBREVIATIONS:
                continue
            spans.append((first, i + 1))
            first = i + 1
        if first < len(self._tokens):
            spans.append((first, len(self._tokens)))
        return spans

    def excerpt(self, start: int, end: int) -> List[str]:
        """
        Returns the tokens that lie entirely inside the character span from start (inclusive) to end (exclusive), in document order and in their canonical form, i.e. normalized the same way the rest of the library normalizes tokens for lookups. An end past the end of the text is clamped to it. Ordinary tokens that the span covers only in part are silently left out. Tokens that the tokenizer treats as atomic (URLs, for example) may never be cut, though: if either boundary of the span falls strictly inside such a token, the library's dedicated error for split tokens is raised, reporting the token's original text and that boundary offset. A boundary exactly on a token edge cuts nothing. A negative start, or an end before the start, raises ValueError.

        Input-Output Arguments
        :param self: Document. The tokenized document; it holds the original text and its tokens.
        :param start: int. Character offset where the span begins (inclusive).
        :param end: int. Character offset where the span stops (exclusive).
        :return: List[str]. Canonical forms of the fully covered tokens, in document order. Empty if the span covers no whole token.
        """
        if start < 0 or end < start:
            raise ValueError(f"invalid character span [{start}, {end})")
        first = bisect_left(self._starts, start)
        stop = bisect_right(self._ends, end)
        # Only the token just before `first` and the token at `stop` can straddle a boundary.
        for index in (first - 1, stop):
            if not 0 <= index < len(self._tokens):
                continue
            tok = self._tokens[index]
            for boundary in (start, end):
                if tok.start < boundary < tok.end and tok.is_atomic:
                    raise AtomicSplitError(tok.text, boundary)
        return [canonical_form(tok.text) for tok in self._tokens[first:stop]]

    def text_between(self, first: int, stop: int) -> str:
        """Original text from the start of token `first` to the end of token `stop - 1`."""
        if not 0 <= first < stop <= len(self._tokens):
            raise IndexError(f"invalid token range [{first}, {stop})")
        return self.text[self._starts[first]:self._ends[stop - 1]]

    def sentences(self) -> List[str]:
        """Original text of every sentence, in order."""
        return [self.text_between(first, stop) for first, stop in self.sentence_spans()]

    def kind_counts(self) -> Dict[str, int]:
        """How many tokens of each kind the document holds."""
        return dict(Counter(tok.kind for tok in self._tokens))

    def atomic_tokens(self) -> List[Token]:
        """The URLs, e-mail addresses and handles of the document, in order."""
        return [tok for tok in self._tokens if tok.is_atomic]
