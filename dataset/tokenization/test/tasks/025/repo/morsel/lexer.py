"""Rule-based lexer that splits raw text into typed tokens."""

from __future__ import annotations

import heapq
import re
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple

from morsel.guards import check_input, check_rule
from morsel.normalize import fold_marks

# Ordered (kind, pattern) rules. Words never contain digits, and a word stops
# right before a negative clitic so that "don't" becomes "do" + "n't".
DEFAULT_RULES: List[Tuple[str, str]] = [
    ("url", r"https?://\S*[^\s.,;:!?'\")\]]"),
    ("email", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("clitic", r"n't\b|'(?:s|re|ve|ll|d|m)\b"),
    ("number", r"\d+(?:[.,]\d+)*"),
    ("word", r"[^\W\d]+?(?=n't\b)|[^\W\d]+"),
    ("punct", r"\.\.\.|[^\w\s]"),
]


class Lexer:
    """Splits text into (kind, surface) tokens with an ordered list of regex rules."""

    def __init__(self, rules: Optional[Sequence[Tuple[str, str]]] = None) -> None:
        compiled = []
        for kind, pattern in DEFAULT_RULES if rules is None else rules:
            check_rule(kind, pattern)
            compiled.append((kind, re.compile(pattern)))
        self._rules: List[Tuple[str, re.Pattern]] = compiled

    @property
    def kinds(self) -> List[str]:
        """Rule kinds in priority order."""
        return [kind for kind, _ in self._rules]

    def with_rule(self, kind: str, pattern: str, before: Optional[str] = None) -> "Lexer":
        """Return a new lexer with one more rule, placed before the rule named `before` or last."""
        rules = [(k, p.pattern) for k, p in self._rules]
        position = len(rules) if before is None else self.kinds.index(before)
        rules.insert(position, (kind, pattern))
        return Lexer(rules)

    def without(self, *kinds: str) -> "Lexer":
        """Return a new lexer that drops the rules of the given kinds."""
        return Lexer([(k, p.pattern) for k, p in self._rules if k not in kinds])

    def lex(self, text: str) -> List[Tuple[str, str]]:
        """
        Splits raw text into typed tokens using the rules of this lexer. The input is first validated with the standard input checks of the library, so rejected input raises the library's input error carrying the matching error code and message; it is then normalized the same way as everywhere else in the library before any rule is applied, and the returned surfaces are taken from the normalized text. Every rule is matched over the whole text and the candidates are consumed from a priority queue: the match that starts first wins, and among matches that start at the same position the rule listed earlier in the lexer wins, even if a later rule matched more characters. A candidate that starts inside an already accepted token is discarded, and characters not covered by any accepted match, such as whitespace, produce no token, so blank input gives an empty list.

        Input-Output Arguments
        :param self: Lexer. The lexer that holds the ordered matching rules.
        :param text: str. The raw text to split.
        :return: List[Tuple[str, str]]. The tokens in text order, each a pair of the rule kind and the matched surface string.
        """
        check_input(text)
        clean = fold_marks(text)
        heap = [
            (match.start(), rank, match.end(), kind)
            for rank, (kind, pattern) in enumerate(self._rules)
            for match in pattern.finditer(clean)
        ]
        heapq.heapify(heap)
        tokens: List[Tuple[str, str]] = []
        cursor = 0
        while heap:
            start, _, end, kind = heapq.heappop(heap)
            if start >= cursor:
                tokens.append((kind, clean[start:end]))
                cursor = end
        return tokens

    def surfaces(self, text: str, skip: Iterable[str] = ("punct",)) -> List[str]:
        """Token strings of the text, leaving out tokens of the given kinds."""
        skipped = set(skip)
        return [surface for kind, surface in self.lex(text) if kind not in skipped]

    def kind_counts(self, text: str) -> Counter:
        """How many tokens of each kind the text contains."""
        return Counter(kind for kind, _ in self.lex(text))

    def longest(self, text: str, n: int = 3) -> List[str]:
        """The n longest distinct token strings, longest first, ties in alphabetical order."""
        distinct = set(self.surfaces(text, skip=()))
        return heapq.nsmallest(n, distinct, key=lambda s: (-len(s), s))
