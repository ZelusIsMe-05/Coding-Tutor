"""Regex tokenizer that keeps character offsets, plus helpers to cut token streams."""

import bisect
import re
from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class Token:
    """A token and its [start, end) character offsets in the source text."""

    text: str
    start: int
    end: int


class CutError(ValueError):
    """An invalid cut position; `code` names the rule that was broken."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class OffsetTokenizer:
    """Splits text into URLs, words with contractions, numbers and single punctuation marks."""

    _PATTERN = re.compile(r"https?://\S+|\w+(?:'\w+)*|[^\w\s]")

    def scan(self, text: str) -> List[Token]:
        """Tokenize the text, keeping each token's character offsets."""
        return [Token(m.group(), m.start(), m.end()) for m in self._PATTERN.finditer(text)]

    def _check_cuts(self, tokens: Sequence[Token], cuts: Sequence[int]) -> None:
        """Raise CutError unless every cut is a usable boundary in the token stream.

        Codes: TK201 cuts not strictly increasing, TK202 cut not strictly between the first
        token's start and the last token's end, TK203 cut strictly inside a token.
        """
        low = tokens[0].start if tokens else 0
        high = tokens[-1].end if tokens else 0
        starts = [token.start for token in tokens]
        previous = None
        for cut in cuts:
            if previous is not None and cut <= previous:
                raise CutError("TK201", f"cut {cut} does not come after cut {previous}")
            if not low < cut < high:
                raise CutError("TK202", f"cut {cut} is outside the token span {low}-{high}")
            index = bisect.bisect_right(starts, cut) - 1
            if tokens[index].start < cut < tokens[index].end:
                raise CutError("TK203", f"cut {cut} falls inside token {tokens[index].text!r}")
            previous = cut

    def partition(self, tokens: Sequence[Token], cuts: Sequence[int]) -> List[List[Token]]:
        """
        Splits a token stream into consecutive groups at the given character offsets, for example at sentence boundaries found by another component. A token goes to the group after a cut when it starts at or after the cut offset. The cuts are validated before anything else, in the same way the tokenizer validates cut positions everywhere, so malformed cuts raise the tokenizer's cut error with its usual code: when the cuts are not strictly increasing, when a cut is not strictly inside the span covered by the tokens, or when a cut falls inside a token. Several cuts in the same gap never produce an empty group. With no cuts all tokens form one group, and no tokens give an empty list.

        Input-Output Arguments
        :param self: OffsetTokenizer. The tokenizer that produced the tokens.
        :param tokens: Sequence[Token]. Tokens with their character offsets, in text order.
        :param cuts: Sequence[int]. Character offsets at which to cut the stream.
        :return: List[List[Token]]. The non-empty groups of tokens, in text order.
        """
        self._check_cuts(tokens, cuts)
        starts = [token.start for token in tokens]
        groups = []
        begin = 0
        for cut in cuts:
            stop = bisect.bisect_left(starts, cut)
            if stop > begin:
                groups.append(list(tokens[begin:stop]))
            begin = stop
        if begin < len(tokens):
            groups.append(list(tokens[begin:]))
        return groups

    def head(self, tokens: Sequence[Token], cut: int) -> List[Token]:
        """Return the tokens that start before the cut, after validating it like any other cut."""
        self._check_cuts(tokens, [cut])
        starts = [token.start for token in tokens]
        return list(tokens[:bisect.bisect_left(starts, cut)])
